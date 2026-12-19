"""L3 numerical producer and participant-side owner transport.

This module owns no control-store connection or trainer signing key. The
participant supplies its authenticated reads and signer in the supervisor;
the backend calls capture at its existing model-safe capture/fold points.
The participant/services mounts are explicit consumers, not environment flags.
"""
from __future__ import annotations

import math
import time
import torch
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

from mesh.control import schema as S
from mesh.runtime.fleet_formats.adapters import Contribution
from mesh.runtime.fleet_formats.tensors import TensorSpec, capture, require_spec
from mesh.runtime.trunk_client import _EF_CONTRIBUTION
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.REFUSED_BINDING, message='owner input refused'):
    if not ok:
        raise DynError(status, message)


@dataclass(frozen=True, init=False)
class CompletedWork:
    """Actual G completions at one accepted source cut, not local step counts."""
    grant_id: str
    participant_id: str
    incarnation: int
    actual_tokens: int
    head_cid: bytes
    binding_bytes: bytes
    productive_body: bytes | None = None

    def __init__(self):
        raise DynError(D.REFUSED_AUTH, 'use CompletedWork.from_cut')

    @classmethod
    def from_cut(cls, cut, grant_id, parts):
        from mesh.runtime.committed_reads import CommittedReadCut
        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
        require(cut._run['v'] == 1, D.REFUSED_RECEIPT,
                'rank-one work requires independent signed productive evidence')
        grant = cut.issued_range(grant_id)
        require((grant['participant_id'], grant['incarnation']) ==
            (cut.participant_id, cut.incarnation), D.WRONG_INCARNATION)
        work = cut.terminal_work(grant_id, parts)
        require(work.grant_raw == cbor.encode(grant) and work.head_cid == cut.head_cid,
                D.REFUSED_RECEIPT)
        total = work.completed_input_tokens
        require(0 < total <= grant['token_count'], D.REFUSED_RECEIPT)
        cut._check_current()
        obj = object.__new__(cls)
        for k, v in dict(grant_id=grant_id, participant_id=cut.participant_id,
                incarnation=cut.incarnation, actual_tokens=total, head_cid=cut.head_cid,
                binding_bytes=cbor.encode(S.binding_of(cut.binding))).items():
            object.__setattr__(obj, k, v)
        return obj

    @classmethod
    def from_productive_cut(cls, cut, grant_id, *, key, signed_work, now_ms):
        from mesh.runtime.committed_reads import CommittedReadCut
        from mesh.control import members as M
        from mesh.data.work_proof import validate_measured_work
        require(type(cut) is CommittedReadCut and cut._run['v'] == 2, D.REFUSED_AUTH)
        require(type(key) is str and key.startswith('productive-work/'), D.REFUSED_BINDING)
        row = cut.record('services', key, S.PRODUCTIVE_WORK_EVIDENCE_V2)
        work = validate_measured_work(row.value, row.raw, signed_work, read_blob=cut.blob, now_ms=now_ms)
        cursor = cut.record('services', 'source/' + key, M.PROJECTION_CURSOR).value
        require((cursor['source_lineage'], cursor['source_generation'], cursor['source_revision'],
                 cursor['floor_generation'], cursor['dependencies']) ==
                (work['lineage_id'], work['source_generation'], work['source_revision'],
                 work['source_generation'], work['dependencies']), D.REFUSED_PREDECESSOR)
        grant = cut.issued_range(grant_id)
        require(S.binding_of(work) == cut.binding and
                (work['participant_id'], work['incarnation']) == (cut.participant_id, cut.incarnation)
                and (grant['participant_id'], grant['incarnation']) == (cut.participant_id, cut.incarnation)
                and work['grant_cid'] == ids.cid(cbor.encode(grant))
                and work['policy_cid'] == ids.cid(cut.policy().raw)
                and work['work_class'] == 'training'
                and 0 < work['productive_unmasked_tokens'] <= work['input_tokens'] <= grant['token_count'],
                D.REFUSED_BINDING, 'productive grant/subject/count differs')
        dependencies = cbor.decode(cut.blob(work['dependencies']))
        S.dependency_vector_bytes(dependencies)
        require({work[k] for k in ('grant_cid', 'assignment_cid', 'payload_cid', 'measurement_cid')}
                <= {d['cid'] for d in dependencies}, D.REFUSED_RECEIPT)
        for dependency in dependencies:
            cut.blob(dependency['cid'])
        cut._participant_fences()
        cut._check_current()
        obj = object.__new__(cls)
        for k, v in dict(grant_id=grant_id, participant_id=cut.participant_id, incarnation=cut.incarnation,
                actual_tokens=work['productive_unmasked_tokens'], head_cid=cut.head_cid,
                binding_bytes=cbor.encode(S.binding_of(cut.binding)), productive_body=row.raw).items():
            object.__setattr__(obj, k, v)
        return obj


def pair8_pack(raw):
    """Bind the current CPU pair8 implementation; do not implement a codec."""
    import torch
    from mesh.runtime.compression.ternary24_wire import pack_ternary24_pairs
    return pack_ternary24_pairs(torch.frombuffer(bytearray(raw), dtype=torch.int8)).numpy().tobytes()


def pair8_unpack(raw, numel):
    import torch
    from mesh.runtime.compression.ternary24_wire import unpack_ternary24_pairs
    return unpack_ternary24_pairs(torch.frombuffer(bytearray(raw), dtype=torch.uint8), numel).numpy().tobytes()


def evidence_sent(payload):
    """Trusted EF decoder for the existing FHE payload, selected locally."""
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    return factor_values(FederatedHeadEvidence.from_bytes(payload))


def factor_values(artifact):
    """Decode the actual sent factors of one validated FHE artifact."""
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    require(type(artifact) is FederatedHeadEvidence, D.REFUSED_BINDING)
    row = artifact.decode_factor_row(device='cpu').float().reshape(-1)
    values = tuple(float(x) for x in row.tolist())
    require(bool(values) and all(math.isfinite(x) for x in values), D.REFUSED_DIGEST)
    return values


def evidence_norm(payload):
    """F's measured norm for this explicitly configured CPU payload decoder."""
    return factor_norm(evidence_sent(payload))


def factor_norm(values):
    norm = math.sqrt(math.fsum(x*x for x in values))
    require(math.isfinite(norm), D.REFUSED_DIGEST)
    return norm


@dataclass(frozen=True)
class NumericalCapture:
    payload: bytes
    factors: object                 # TensorBytes: original dtype/axes, no float conversion
    sent: tuple[float, ...]         # exact configured decoder result, including sparse zeroes
    pair8: bytes
    base_version: int
    scale_version: int
    base_checksum: str
    sequence: int
    layer: int
    expert: int


class CpuOwnerProvider:
    """Capture real CPU bridge tensors using its current codec and recipe.

    factor_specs is receiver/backend configuration, keyed by (layer, expert).
    A missing spec, wrong orientation/name/dtype/version or non-pair8 base
    refuses. No full model is allocated and no accelerator is probed.
    """
    def __init__(self, bridge, *, run_id, factor_specs, model_specs=None, stream_ids=None):
        require(bridge.run_id == run_id)
        self.bridge, self.run_id = bridge, run_id
        self.factor_specs = dict(factor_specs)
        self.model_specs = dict(model_specs or {})
        self.stream_ids = dict(stream_ids or {})
        require(bool(self.factor_specs) and all(type(s) is TensorSpec for s in self.factor_specs.values()))

    def capture(self, *, runtime_index, expert_id, source_step):
        from mesh.runtime.fleet_formats.adapters import pack_pair8, unpack_pair8
        require(not getattr(self.bridge.coordinator, '_ownership_tainted', False), D.REFUSED_STATE, 'tainted owner box')
        runtime = self.bridge.coordinator.runtimes[runtime_index]
        require(runtime.b_up.device.type == 'cpu', D.REFUSED_STATE, 'CPU capture requires CPU resident tensors')
        key = (runtime.layer_ordinal, expert_id)
        require(key in self.factor_specs)
        snap = self.bridge.capture_local_head(runtime_index=runtime_index, expert_id=expert_id)
        tensor = snap.factor_rows
        require(tensor.device.type == 'cpu' and tensor.is_contiguous())
        spec = TensorSpec('factor_rows', str(tensor.dtype).removeprefix('torch.'),
                          tuple(tensor.shape), ('expert', 'factor'))
        require_spec(spec, self.factor_specs[key])
        factors = capture(spec, tensor.view(torch.uint8).numpy(), byteorder='little', layout='C', raw_byte_view=True)
        prepared = self.bridge.prepare_local_evidence(snap, source_step=source_step)
        state = self.bridge.read_authoritative_state(runtime_index=runtime_index,
                                                     expert_id=expert_id, force_checksum=True)
        require(state.base_version == snap.base_version and state.checksum == snap.base_checksum,
                D.REFUSED_PREDECESSOR, 'base moved during CPU capture')
        codes = state.codes.detach()
        require(codes.device.type == 'cpu' and str(codes.dtype) == 'torch.int8')
        raw = codes.contiguous().numpy().tobytes()
        packed = pack_pair8(raw, pack=pair8_pack)
        require(unpack_pair8(packed, len(raw), pack=pair8_pack, unpack=pair8_unpack) == raw,
                D.REFUSED_DIGEST)
        artifact = prepared.encoded.artifact
        m = artifact.manifest
        require((m.run_id, m.key.layer_index, m.key.expert_id, m.base_version, m.snapshot_sequence,
                 m.base_checksum) == (self.run_id, *key, state.base_version, snap.sequence, state.checksum))
        payload = artifact.to_bytes()
        sent = evidence_sent(payload)
        return NumericalCapture(payload, factors, sent, packed, state.base_version,
                                state.scale_version, state.checksum, snap.sequence, *key)

    def capture_model(self, *, geometry, block):
        """L3's existing keyframe-list format, extracted from actual folds.

        Each expert keeps its own actual version and scale version. The
        backend pins projection names/axes; there is no generated model or
        guessed fold version. The actual bridge preflights FRS2/FRS3 and its
        resident empty or factored carry layout before returning bytes.
        """
        import torch
        from mesh.runtime.federated_relora_state import encode_federated_expert_state
        require(not getattr(self.bridge.coordinator, '_ownership_tainted', False), D.REFUSED_STATE, 'tainted owner box')
        items = []
        for b, layer, expert in sorted(geometry.slots):
            if b != block:
                continue
            index = next((i for i, r in enumerate(self.bridge.coordinator.runtimes) if r.layer_ordinal == layer), None)
            require(index is not None and (layer, expert) in self.model_specs)
            runtime = self.bridge.coordinator.runtimes[index]
            require(runtime.b_up.device.type == 'cpu', D.REFUSED_STATE)
            state = self.bridge.read_authoritative_state(runtime_index=index, expert_id=expert, force_checksum=True)
            names = ['up', 'gate', 'down'] if runtime.has_gate else ['up', 'down']
            specs = self.model_specs[layer, expert]
            require(set(specs) == set(names))
            shapes = []
            for name in names:
                bank = getattr(runtime.state, 't_dn' if name == 'down' else 't_'+name)
                spec = TensorSpec(name, str(bank.dtype).removeprefix('torch.'),
                                  tuple(bank.shape[1:]), ('output', 'input'))
                require_spec(spec, specs[name])
                shapes.append([name, list(spec.shape)])
            require(sum(math.prod(shape) for _, shape in shapes) == state.codes.numel())
            encoded = encode_federated_expert_state(torch.empty(0, dtype=torch.int8), state.codes,
                state.alphas, state.carry, kind='keyframe', base_version=-1,
                new_version=state.base_version, scale_version=state.scale_version,
                scale_rows=runtime.scale_rows)
            require(encoded.state_checksum == state.checksum, D.REFUSED_DIGEST)
            item = dict(layer=layer, expert=expert, new_version=state.base_version,
                scale_version=state.scale_version, checksum=state.checksum,
                payload=encoded.payload, shapes=shapes)
            decoded = self.bridge.decode_owner_keyframe(item, runtime_index=index, expert_id=expert)
            require(decoded.scale_version == state.scale_version, D.REFUSED_DIGEST)
            items.append(item)
        require(bool(items), D.REFUSED_BINDING)
        return cbor.encode(items)

    def capture_block(self, *, geometry, block, consumed_vector, publication_lineage, router_balancing):
        """Extract the full current numerical/warm state at a trainer safe point.

        The caller supplies authenticated lineage/intake/router context. This
        is a candidate only: E's signed frame, receipts and live CAS authorize
        publication; handoff's all-rank abort/readback authorizes warm install.
        """
        from mesh.runtime.dyn_ownership.state import export_slot, pack
        from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, BlockInstallState
        from mesh.runtime.dyn_ownership.handoff import _master_bytes
        components = {name: {} for name in BLOCK_COMPONENTS}
        require(type(publication_lineage) is bytes and type(consumed_vector) is bytes)
        cbor.check(publication_lineage)
        from mesh.runtime.backbone.dyn_handlers.publication import vector
        vector(cbor.decode(consumed_vector))
        for b, layer, expert in geometry.slots:
            if b != block:
                continue
            index = next((i for i, r in enumerate(self.bridge.coordinator.runtimes) if r.layer_ordinal == layer), None)
            require(index is not None and self.bridge.coordinator.runtimes[index].b_up.device.type == 'cpu',
                    D.REFUSED_STATE)
            row = export_slot(self.bridge.coordinator, index, expert, bridge=self.bridge)
            for name, value in row.items():
                components[name][layer, expert] = _master_bytes(value) if name == 'fp32_masters' else pack(value)
        # Read two independently maintained backend ledgers at the safe point.
        # A caller vector alone is never evidence that the backend consumed it.
        bookkeeping = self.bridge.owner_bookkeeping(geometry=geometry, block=block, stream_ids=self.stream_ids)
        for name in ('evidence_watermarks', 'consumed_sequences'):
            require(bookkeeping[name] == consumed_vector, D.REFUSED_PREDECESSOR,
                    'captured intake differs from committed consumed vector')
            components[name][None] = bookkeeping[name]
        components['router_balancing'][None] = pack(router_balancing)
        components['publication_lineage'][None] = publication_lineage
        state = BlockInstallState.create(geometry, block, components)
        state.check_consumed_vector(ids.cid(consumed_vector))
        return state

    def install_model(self, raw, *, geometry, block):
        """Learner install callback, invoked only after authenticated E coverage.

        Preflight the whole resident cohort through the existing decoder and
        coordinator, then commit at the caller's model safe point. Warm owner
        handoff remains the exact-state/collective install path.
        """
        from mesh.model.federated_relora import _FoldItem
        rows = cbor.decode(raw)
        expected = {(l, e) for b, l, e in geometry.slots if b == block}
        require(type(rows) is list and len(rows) == len(expected) > 0, D.REFUSED_BINDING)
        items, decoded, previous, seen = [], [], [], set()
        for row in rows:
            key = row['layer'], row['expert']
            require(key in expected and key not in seen and key in self.model_specs, D.REFUSED_BINDING)
            seen.add(key)
            index = next((i for i, r in enumerate(self.bridge.coordinator.runtimes) if r.layer_ordinal == key[0]), None)
            require(index is not None, D.REFUSED_BINDING)
            runtime = self.bridge.coordinator.runtimes[index]
            require(runtime.b_up.device.type == 'cpu', D.REFUSED_STATE)
            for name, shape in row['shapes']:
                require_spec(TensorSpec(name, 'int8', tuple(shape), ('output', 'input')), self.model_specs[key][name])
            state = self.bridge.read_authoritative_state(runtime_index=index, expert_id=key[1], force_checksum=True)
            data = self.bridge.decode_owner_keyframe(row, runtime_index=index, expert_id=key[1])
            require(data.codes.numel() == sum(math.prod(shape) for _, shape in row['shapes']), D.REFUSED_DIGEST)
            require(data.new_version >= state.base_version and data.scale_version >= state.scale_version
                and (data.new_version != state.base_version or data.state_checksum == state.checksum), D.REFUSED_PREDECESSOR)
            items.append(_FoldItem(index, key[1]))
            decoded.append(data)
            previous.append((state.base_version, state.scale_version, state.checksum))
        prepared = self.bridge.coordinator.prepare_code_install(items, torch.cat([d.codes for d in decoded]),
            torch.cat([d.alphas for d in decoded]), torch.tensor([[d.new_version, d.scale_version] for d in decoded]),
            torch.stack([d.carry for d in decoded]), advance_versions=True, allow_version_jump=True)
        for item, prior in zip(items, previous):
            current = self.bridge.read_authoritative_state(runtime_index=item.runtime_index, expert_id=item.expert_id, force_checksum=True)
            require((current.base_version, current.scale_version, current.checksum) == prior, D.REFUSED_PREDECESSOR)
        try:
            require(self.bridge.coordinator.commit_code_install(prepared), D.REFUSED_STATE)
            for item, data in zip(items, decoded):
                actual = self.bridge.read_authoritative_state(runtime_index=item.runtime_index, expert_id=item.expert_id, force_checksum=True)
                require((actual.base_version, actual.scale_version, actual.checksum) ==
                        (data.new_version, data.scale_version, data.state_checksum), D.REFUSED_DIGEST)
        except BaseException as exc:
            self.bridge.coordinator._ownership_tainted = True
            from mesh.runtime.promotion_adoption import FailoverNodeAbort
            raise FailoverNodeAbort('owner model install/readback failed; discard whole box') from exc

        return tuple(data.state_checksum for data in decoded)


def sign_capture(captured, work, *, binding, participant_id, incarnation, frag, version,
                 sequence, rng_context, sign_contribution, participant_pubkey):
    """Supervisor signs the real capture and authenticated actual-token proof.

    sign_contribution(body_bytes) uses the participant's existing node signer;
    the rank receives only the packet. EF capture must precede any transport.
    """
    require(type(work) is CompletedWork and type(captured) is NumericalCapture)
    require((work.participant_id, work.incarnation, work.binding_bytes) ==
            (participant_id, incarnation, cbor.encode(S.binding_of(binding))), D.WRONG_INCARNATION)
    require(ids.participant_id(participant_pubkey) == participant_id, D.REFUSED_SIGNATURE)
    require(type(sequence) is int and sequence > 0 and type(version) is int
        and captured.base_version == version - 1, D.REFUSED_PREDECESSOR)
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    manifest = FederatedHeadEvidence.from_bytes(captured.payload).manifest
    require((manifest.run_id, manifest.key.layer_index, manifest.key.expert_id,
             manifest.base_version, manifest.base_checksum, manifest.snapshot_sequence) ==
            (binding['run_id'], captured.layer, captured.expert, captured.base_version,
             captured.base_checksum, captured.sequence), D.REFUSED_BINDING)
    sent = evidence_sent(captured.payload)
    require(sent == captured.sent, D.REFUSED_DIGEST)
    norm = evidence_norm(captured.payload)
    if work.productive_body is not None:
        measured = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(work.productive_body)
        require((measured['seq'], measured['base_version'], measured['payload_cid'],
                 measured['payload_digest'], measured['norm'], measured['rng_context']) ==
                (sequence, captured.base_version, ids.cid(captured.payload), ids.sha256(captured.payload),
                 cbor.f64be(norm), rng_context), D.REFUSED_BINDING, 'capture differs from signed productive work')
    body = dict(v=1, **S.binding_of(binding), participant_id=participant_id, incarnation=incarnation,
        frag=frag, version=version, base_version=captured.base_version, sequence=sequence,
        actual_tokens=work.actual_tokens, grant_id=work.grant_id, staleness=0,
        rng_context=rng_context, norm=cbor.f64be(norm), payload_cid=ids.cid(captured.payload),
        payload_digest=ids.sha256(captured.payload))
    raw = _EF_CONTRIBUTION.encode(body)
    Contribution.from_bytes(raw, captured.payload, schema=_EF_CONTRIBUTION)
    packet = sign_contribution(raw)
    verified = envelope.verify('trunk-contribution', packet, participant_pubkey)
    require(verified.body_bytes == raw, D.REFUSED_DIGEST)
    return packet


class SupervisorOwnerProvider:
    """Participant mount: reuse the one JoinedLearner, reads and RPC signer.

    This runs in the supervisor, with its existing node identity. The rank
    supplies numerical captures, never credentials, a store URL or authority
    callbacks. Participant owns adding these operations to its rank bridge.
    """
    def __init__(self, learner, reads, *, journal):
        require(learner.pid == reads.participant_id and learner.inc == reads.incarnation,
                D.WRONG_INCARNATION)
        require(S.binding_of(learner.run_object) == S.binding_of(reads.binding), D.WRONG_RUN)
        self.learner, self.reads = learner, reads
        require(type(journal) is OwnerRpcJournal, D.REFUSED_STATE, 'persist owner requests before first send')
        self.transport = OwnerTransport(learner._wire, learner.session.poller.signer, journal=journal)

    def sign_capture(self, captured, *, grant_id, parts, frag, version, sequence, rng_context, deadline,
                     productive_key=None, signed_work=None, now_ms=None):
        learner = self.learner
        learner._check()
        cut = self.reads.cut(deadline=deadline)
        work = (CompletedWork.from_cut(cut, grant_id, parts) if cut._run['v'] == 1 else
                CompletedWork.from_productive_cut(cut, grant_id, key=productive_key,
                    signed_work=signed_work, now_ms=now_ms))
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        learner._check()
        pub = envelope.pubkey_of_seed(learner.identity.seed)
        return sign_capture(captured, work, binding=learner.run_object, participant_id=learner.pid,
            incarnation=learner.inc, frag=frag, version=version, sequence=sequence,
            rng_context=rng_context, participant_pubkey=pub,
            sign_contribution=lambda raw: envelope.sign('trunk-contribution', raw, learner.identity.seed))

    def prepare_frame(self, *, block, model, contribution_ids, consumed_vector, boundary, chunk, deadline,before_sign=None):
        """A signed candidate against one accepted cut; receipts still required."""
        from mesh.runtime.backbone.dyn_handlers import publication as E
        learner = self.learner
        learner._check()
        _,cancel=getattr(learner._wire,'request_context',(None,None))
        cut = self.reads.cut(deadline=deadline,cancel=cancel)
        own = cut.ownership(block).value
        require((own['holder_pid'], own['holder_inc'], own['state']) ==
            (learner.pid, learner.inc, 'ACTIVE'), D.REFUSED_TERM)
        # Initial head absence is proven by the accepted source cover, never
        # inferred from an unsigned Get page or an unavailable lookup.
        row = cut.head_optional(block)
        previous = None if row is None else row.value
        require(previous is None or previous['term'] == own['term'], D.REFUSED_TERM)
        verifier_digest = None
        if previous is None and learner.run_object.get('native_initialization', {}).get('v') in (2, 3):
            from mesh.runtime.fleet_native_initial_publish import first_frame_proof
            require(own['term'] == 1 and contribution_ids == consumed_vector == [] and
                boundary == chunk == 0, D.REFUSED_PREDECESSOR)
            verifier_digest, assignment_expires_ms = first_frame_proof(self, cut, block=block, model=model)
        elif (previous is not None and learner.run_object.get('native_initialization', {}).get('v') == 3 and
              'native_fold_round' in learner.run_object and (previous['term'], previous['fold_seq']) == (1, 1)):
            from mesh.runtime.fleet_native_trained_frame import proof
            verifier_digest, assignment_expires_ms = proof(self, cut, block=block, model=model,
                contribution_ids=contribution_ids, consumed_vector=consumed_vector, boundary=boundary,
                chunk=chunk, previous=previous)
        clock = cut.clock_source()
        payload = E.encode_payload(model, [] if previous is None else previous['consumed_vector'], consumed_vector,
            contribution_ids, dict(clock_seq=clock['clock_seq'], served=clock['served']))
        cut._check_current()
        learner._check()
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        if before_sign is not None:
            require(callable(before_sign),D.REFUSED_BINDING)
            before_sign()
        # Persisting SIGNING can wait on IO. It never extends this caller's
        # original authority to create the first frame signature.
        from mesh.runtime.committed_reads import ReadBudget as SigningBudget
        _,signing_cancel=getattr(learner._wire,'request_context',(None,None))
        SigningBudget(deadline,signing_cancel).check()
        if verifier_digest is not None:
            cut._participant_fences()
            cut._check_current()
            require(time.time_ns() // 1_000_000 < assignment_expires_ms, D.REFUSED_DEADLINE)
        frame = E.encode_frame(learner.run_object, block=block, term=own['term'],
            fold_seq=1 if previous is None else previous['fold_seq']+1, payload=payload,
            prev_chain_hash=bytes(32) if previous is None else previous['chain_hash'], seed=learner.identity.seed)
        head = E.head_for_frame(frame, previous=previous)
        if verifier_digest is not None:
            head['verifier_digest'] = verifier_digest
        return E.fold_q(learner.pid, learner.inc, boundary, chunk, partition=cut._home(block)), head, frame


@dataclass(frozen=True)
class PendingOwnerRpc:
    service: str
    method: str
    auth: bytes
    raw: bytes
    deadline: float
    mutation: bool
    frames: tuple[bytes, ...] = ()


class OwnerRpcJournal:
    """Durable original frames; a restart may load, never replace, an identity.

    Deadline is the original monotonic budget on this host. After a reboot an
    expired budget cannot be renewed. Trainerfinish owns persisting this journal
    before first send and retaining it across UNKNOWN outcomes.
    """
    def __init__(self, path, *, concurrent_readers=False):
        import os
        import sqlite3
        import threading
        from pathlib import Path
        path = Path(path)
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        boot = self._boot_identity()
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        if concurrent_readers and not self.db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
            # Live observers keep read-only snapshots while the supervisor
            # atomically commits a full physical state and its native source.
            # Choose WAL on creation. Existing journals keep their on-disk
            # mode, including retained operation identities after a restart.
            self.db.execute('PRAGMA journal_mode=WAL').fetchone()
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS owner_rpc (identity BLOB PRIMARY KEY, frame BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS owner_boot (id INTEGER PRIMARY KEY CHECK(id=1), boot BLOB NOT NULL)')
        old = self.db.execute('SELECT boot FROM owner_boot WHERE id=1').fetchone()
        if old is None and self.db.execute('SELECT 1 FROM owner_rpc LIMIT 1').fetchone() is None:
            self.db.execute('INSERT INTO owner_boot VALUES (1,?)', (boot,))
            old = (boot,)
        self.same_boot = old is not None and old[0] == boot
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _boot_identity():
        import sys
        from pathlib import Path
        if sys.platform == 'linux':
            return Path('/proc/sys/kernel/random/boot_id').read_bytes().strip()
        if sys.platform == 'darwin':
            import ctypes
            # Read the SAME live kern.boottime on every call. Forking sysctl
            # after gRPC/Torch starts can consume the original send window.
            # Darwin timeval is time_t(long), suseconds_t(int), native padding.
            class Timeval(ctypes.Structure):
                _fields_=[('seconds',ctypes.c_long),('microseconds',ctypes.c_int)]
            try:
                read=ctypes.CDLL(None,use_errno=True).sysctlbyname
                read.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),
                    ctypes.c_void_p,ctypes.c_size_t]
                read.restype=ctypes.c_int
                value=Timeval()
                size=ctypes.c_size_t(ctypes.sizeof(value))
                result=read(b'kern.boottime',ctypes.byref(value),ctypes.byref(size),None,0)
            except (OSError,AttributeError):
                raise DynError(D.RETRY_UNAVAILABLE,'boot identity unavailable') from None
            require(result==0 and size.value==ctypes.sizeof(value) and value.seconds>=0
                and 0<=value.microseconds<1000000,D.RETRY_UNAVAILABLE,'boot identity unavailable')
            return f'{value.seconds}:{value.microseconds}'.encode('ascii')
        raise DynError(D.RETRY_UNAVAILABLE, 'owner replay requires a stable OS boot identity')

    @staticmethod
    def identity(pending):
        b = envelope.open_envelope(pending.auth)['_body']
        require(b['method'] == pending.method and b['payload_digest'] == ids.sha256(pending.raw), D.PAYLOAD_FORK)
        return cbor.encode([b[k] for k in ('run_genesis_id', 'run_id', 'lineage_id',
                                         'participant_id', 'incarnation', 'method', 'sequence')])

    @staticmethod
    def frame(pending):
        return cbor.encode(dict(service=pending.service, method=pending.method, auth=pending.auth,
            raw=pending.raw, deadline=cbor.f64be(pending.deadline), mutation=pending.mutation, frames=list(pending.frames)))

    def record(self, pending, *, cancel=None):
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_state_transfer import _bounded_statements

        require(self.same_boot, D.UNKNOWN_COMMIT, 'original monotonic budget belongs to another boot')
        budget = ReadBudget(pending.deadline, cancel)
        key, raw = self.identity(pending), self.frame(pending)
        with budget.locked(self.lock), _bounded_statements(self.db, budget.deadline, cancel) as execute:
            execute('INSERT OR IGNORE INTO owner_rpc VALUES (?,?)', (key, raw))
            row = execute('SELECT frame FROM owner_rpc WHERE identity=?', (key,)).fetchone()
            require(row is not None and row[0] == raw, D.PAYLOAD_FORK, 'journaled owner identity changed')
        return pending

    @contextmanager
    def _reader(self, budget):
        from mesh.runtime.fleet_state_transfer import _bounded_statements

        lock = self.lock if budget is None else budget.locked(self.lock)
        statements = (nullcontext(self.db.execute) if budget is None else
                      _bounded_statements(self.db, budget.deadline, budget.cancel))
        with lock, statements as execute:
            yield execute

    def contains(self, pending, *, budget=None):
        require(self.same_boot, D.UNKNOWN_COMMIT if pending.mutation else D.REFUSED_DEADLINE,
                'resolve retained identity after reboot; never renew its original budget')
        key = self.identity(pending)
        with self._reader(budget) as execute:
            row = execute('SELECT frame FROM owner_rpc WHERE identity=?', (key,)).fetchone()
        return row is not None and row[0] == self.frame(pending)

    def contains_for_send(self, pending, budget):
        try:
            return self.contains(pending, budget=budget)
        except DynError as exc:
            if exc.status not in (D.RETRY_UNAVAILABLE, D.REFUSED_DEADLINE):
                raise
            # Earlier deliveries of this retained mutation can still have
            # committed. The stopped reader cannot resolve them.
            raise DynError(D.UNKNOWN_COMMIT if pending.mutation else D.REFUSED_DEADLINE) from exc

    def pending(self, *, budget=None):
        with self._reader(budget) as execute:
            rows = execute('SELECT frame FROM owner_rpc ORDER BY identity').fetchall()
        result = []
        for raw, in rows:
            if budget is not None:
                budget.check()
            b = cbor.decode(raw)
            b['deadline'] = cbor.from_f64be(b['deadline'])
            b['frames'] = tuple(b.get('frames', ()))
            result.append(PendingOwnerRpc(**b))
        return tuple(result)

    def close(self):
        self.db.close()


class OwnerTransport:
    """Existing participant relay pool; retain signed identity and deadline.

    Never re-sign inside a failover/retry. Missing upload/receipt descriptors
    remain unavailable until schema/services/participant mount them.
    """
    METHODS = {('DynPublication', 'PublishState'): True, ('DynPublication', 'Ack'): True,
               ('DynTrunk', 'Contribute'): True, ('DynTrunk', 'QueryRound'): False,
               ('DynBlob', 'Put'): True, ('DynFAA','Submit'): True, ('DynFAA','Query'): False}

    def __init__(self, wire, signer, *, journal=None):
        self.wire, self.signer = wire, signer
        self.journal = journal
        self._prepared = {}

    def prepare(self, service, method, body, *, deadline, cancel=None):
        require((service, method) != ('DynBlob', 'Put'), D.REFUSED_BINDING, 'use prepare_upload for normalized Put')
        require((service, method) in self.METHODS, D.RETRY_UNAVAILABLE, 'owner operation is not mounted')
        require(type(deadline) in (int, float) and math.isfinite(deadline)
                and time.monotonic() < deadline, D.REFUSED_DEADLINE)
        raw = cbor.encode(body)
        require(len(raw) <= 64 << 10, D.REFUSED_LIMIT)
        pending = PendingOwnerRpc(service, method, self.signer.sign(method, raw, deadline=deadline), raw,
                                  deadline, self.METHODS[service, method])
        return self._record(pending, cancel=cancel)

    def _record(self, pending, *, cancel=None):
        if self.journal is not None:
            self.journal.record(pending, cancel=cancel)
        key = OwnerRpcJournal.identity(pending)
        require(key not in self._prepared or self._prepared[key] == pending, D.PAYLOAD_FORK)
        self._prepared[key] = pending
        return pending

    def prepare_upload(self, body, *, binding, deadline):
        return self._prepare_upload_payloads((cbor.encode(body),),binding=binding,deadline=deadline)

    def prepare_upload_pages(self, pages, *, binding, deadline):
        require(type(pages) is list and bool(pages),D.REFUSED_BINDING)
        return self._prepare_upload_payloads(tuple(cbor.encode(dict(kind='block-state-page',page=raw))
            for raw in pages),binding=binding,deadline=deadline)

    def _prepare_upload_payloads(self, payloads, *, binding, deadline):
        sign = self.draft_upload(payloads, binding=binding, deadline=deadline)
        return sign()

    def draft_upload(self, payloads, *, binding, deadline):
        """Normalize the original Put before reserving its journal and signer."""
        from mesh.runtime.backbone import backbone_pb2 as pb
        from mesh.runtime.backbone.dyn_handlers.publication import normalize_put
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        require(1 <= len(payloads) <= 128 and all(len(raw) <= S.BULK_BYTES for raw in payloads)
            and sum(map(len,payloads)) <= 8*S.BULK_BYTES,D.REFUSED_LIMIT)
        frames = [pb.Frame(payload=raw) for raw in payloads]
        frame = frames[0]
        frame.header.run_id = binding['run_id']
        frame.header.total_bytes = sum(map(len,payloads))
        # Use E's sole normalizer to derive the preimage, including all Header
        # semantics. Missing auth on this internal draft is the only expected
        # error; the final signed frame is normalized again before journaling.
        try:
            normalized = normalize_put(tuple(f.SerializeToString() for f in frames), deadline, build_payload=False)
        except DynError as exc:
            require(exc.status == D.BAD_CANONICAL and hasattr(exc, 'request'), D.BAD_CANONICAL)
            normalized = exc.request
        preimage = normalized.payload_preimage

        def sign():
            require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
            auth = self.signer.sign('Put', preimage, deadline=deadline)
            frame.header.signed_rpc_auth = auth
            frame.header.protocol_version = envelope.open_envelope(auth)['_body']['protocol_version']
            raw_frames = tuple(f.SerializeToString() for f in frames)
            normalized = normalize_put(raw_frames, deadline, build_payload=False)
            return self._record(PendingOwnerRpc('DynBlob', 'Put', auth, normalized.payload_preimage,
                                               deadline, True, raw_frames))
        return sign

    def send(self, pending, *, cancel=None, peer_id=None, _journal_verified=False):
        require(type(pending) is PendingOwnerRpc and
                self.METHODS.get((pending.service, pending.method)) is pending.mutation, D.REFUSED_BINDING)
        if not _journal_verified:
            if self.journal is None:
                known = self._prepared.get(OwnerRpcJournal.identity(pending)) == pending
            else:
                from mesh.runtime.committed_reads import ReadBudget
                known = self.journal.contains_for_send(pending, ReadBudget(pending.deadline, cancel))
            require(known, D.PAYLOAD_FORK, 'owner frame or original deadline changed')
        require(bool(pending.frames) == ((pending.service, pending.method) == ('DynBlob', 'Put')), D.REFUSED_BINDING)
        expired = time.monotonic() >= pending.deadline or (cancel is not None and cancel.is_set())
        require(not expired, D.UNKNOWN_COMMIT if pending.mutation else D.REFUSED_DEADLINE)
        try:
            target = {} if peer_id is None else dict(peer_id=peer_id)
            with self.wire.scope(deadline=pending.deadline, cancel=cancel, **target):
                reply = ((self.wire.call_stream(pending.frames) if hasattr(self.wire, 'call_stream') else
                          OwnerWire.call_stream(self.wire, pending.frames)) if pending.frames else
                         self.wire.call(pending.service, pending.method, pending.auth, pending.raw))
        except DynError as exc:
            if pending.mutation and exc.status in (D.REFUSED_DEADLINE, D.RETRY_UNAVAILABLE):
                raise DynError(D.UNKNOWN_COMMIT, 'owner mutation outcome unknown') from None
            raise
        except Exception:
            raise DynError(D.UNKNOWN_COMMIT if pending.mutation else D.RETRY_UNAVAILABLE,
                           'owner transport outcome unavailable') from None
        require(time.monotonic() < pending.deadline and not (cancel is not None and cancel.is_set()),
                D.UNKNOWN_COMMIT if pending.mutation else D.REFUSED_DEADLINE)
        return reply


from mesh.runtime.join_rpc import PooledJoinRpc


class OwnerWire(PooledJoinRpc):
    """Signed bulk Put on the existing participant relay pool and budget."""
    def faa_exact(self,request,*,deadline,verify_state,cancel=None):
        """Use the shared exact Get receiver through the existing relay pool."""
        import grpc
        from mesh.participant.rpc import RpcReply,TransportFailure
        from mesh.runtime.backbone import dyn_pb2_grpc as rpc
        from mesh.runtime.backbone.client import fetch_faa_version_exact
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        def invoke(client,timeout,cn):
            with self._lock:
                channel = self._channels.get(client.endpoint)
                if channel is None:
                    from mesh.runtime.backbone.tls import make_grpc_channel
                    channel = self._channels[client.endpoint] = make_grpc_channel(client.endpoint)
            stub = rpc.DynBlobStub(channel)
            class BoundedGet:
                def Get(self,request,*,timeout):return stub.Get(request,timeout=min(timeout,attempt_timeout))
            attempt_timeout = timeout
            try:
                header,raw = fetch_faa_version_exact(BoundedGet(),request,deadline=deadline,
                    verify_state=verify_state,cancel=cancel)
                require(not (cn and cn.is_set()),D.REFUSED_DEADLINE)
                return RpcReply(D.OK,0,cbor.encode(dict(header=header,raw=raw)))
            except DynError as exc:return RpcReply(exc.status,0,b'')
        try:
            _,reply = self._dispatch(invoke,budget_s=max(0,deadline-time.monotonic()),
                attempt_s=min(self.timeout,max(0,deadline-time.monotonic())),cancel=cancel)
        except TransportFailure:
            raise DynError(D.RETRY_UNAVAILABLE,'exact FAA Get unavailable') from None
        require(reply.status == D.OK,reply.status)
        value = cbor.decode(reply.body)
        return value['header'],value['raw']

    def call_stream(self, frames):
        import grpc
        from mesh.participant.rpc import TransportFailure, reply_from_pb
        from mesh.runtime.backbone import backbone_pb2 as pb, dyn_pb2_grpc as rpc
        deadline, cancel = getattr(self._scope, 'value', (None, None))
        require(deadline is not None and time.monotonic() < deadline, D.REFUSED_DEADLINE)
        def invoke(client, timeout, cn):
            with self._lock:
                channel = self._channels.get(client.endpoint)
                if channel is None:
                    from mesh.runtime.backbone.tls import make_grpc_channel
                    channel = self._channels[client.endpoint] = make_grpc_channel(client.endpoint)
            future = rpc.DynBlobStub(channel).Put.future((pb.Frame.FromString(raw) for raw in frames),
                                                       timeout=min(timeout, max(0., deadline-time.monotonic())))
            while True:
                if time.monotonic() >= deadline or (cancel is not None and cancel.is_set()) or (cn is not None and cn.is_set()):
                    future.cancel()
                    raise TransportFailure('owner upload cancelled/expired')
                try:
                    return reply_from_pb(future.result(timeout=.05))
                except grpc.FutureTimeoutError:
                    continue
                except grpc.RpcError as exc:
                    code=getattr(exc,'code',lambda:None)()
                    raise TransportFailure('owner upload RPC '+getattr(code,'name','unavailable')) from None
                except grpc.FutureCancelledError:
                    raise TransportFailure('owner upload future cancelled') from None
        try:
            rem = max(0., deadline - time.monotonic())
            attempt_cap = max(self.timeout, 180.0)
            _, reply = self._dispatch(invoke, budget_s=rem,
                attempt_s=min(attempt_cap, rem), cancel=cancel)
            return reply
        except TransportFailure as exc:
            raise DynError(D.UNKNOWN_COMMIT, 'owner upload outcome unknown: '+str(exc)[:160]) from None


@dataclass(frozen=True)
class OwnerSetPlan:
    result: object
    record: bytes
    replay: bytes
    dependencies: bytes

    @property
    def identity(self):
        record = cbor.decode(self.record)
        del record['source_revision']  # unrelated global revisions do not change the numerical set
        return ids.sha256(cbor.encode(dict(record=record, vectors=[dict(
            packet=ids.sha256(x.raw), clipped=[cbor.f64be(v) for v in x.clipped], weight=x.weight)
            for x in self.result.accepted])))


class OwnerSetConsumer:
    """E/F's set-level T2/T5 consumer, with decisions and sum in one CAS.

    The configured FleetScreen and FleetAsync own authenticated source reads;
    this consumer owns retention and exact accepted-set accounting. It performs
    no alternate tensor algebra. Numerical owners receive only accepted clipped
    vectors and terminal integer weights, then bind their output to this plan.
    """
    def __init__(self, screen, *, blobs, asynchronous=None):
        from mesh.runtime.fleet_screen import FleetScreen
        from mesh.runtime.fleet_async import FleetAsync
        require(type(screen) is FleetScreen, D.REFUSED_POLICY)
        require(asynchronous is None or type(asynchronous) is FleetAsync, D.REFUSED_POLICY)
        require(('async_policy' in screen.ro) == (asynchronous is not None), D.REFUSED_POLICY,
                'T5 source must be mounted with the sealed policy')
        if asynchronous is not None:
            require(S.RUN_OBJECTS.encode(screen.ro) == S.RUN_OBJECTS.encode(asynchronous.ro), D.REFUSED_POLICY)
        self.screen, self.asynchronous, self.blobs = screen, asynchronous, blobs
        self.ro = screen.ro

    @staticmethod
    def root_key(object_id):
        return S.rest('root', 'aggregation', object_id)

    def read_keys(self, packets, object_id):
        keys = [*self.screen.read_keys(), self.root_key(object_id)]
        if self.asynchronous is not None:
            for raw in packets:
                keys.extend(self.asynchronous.read_keys(raw))
        return tuple(dict.fromkeys(keys))

    def plan(self, packets, *, tx, reads, object_id, round_id, now_ms):
        from dataclasses import replace
        from fractions import Fraction
        from mesh.control.services.reputation import REPUTATION_RECORD, _reputation_factor
        from mesh.runtime.fleet_screen import FleetScreen, AuthenticatedContribution
        screen = self.screen
        def authenticate(raw, r):
            item = screen.authenticate(raw, r)
            require(type(item) is AuthenticatedContribution, D.REFUSED_AUTH)
            if self.asynchronous is not None:
                accepted = self.asynchronous.authenticate(raw, tx=tx, reads=r, now_ms=now_ms)
                snap = accepted.stamp.snapshot
                require((item.participant_id, item.incarnation, item.sequence, item.actual_tokens) ==
                        (*accepted.identity, snap.actual_tokens), D.REFUSED_BINDING)
                from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
                b = CONTRIBUTION.decode(envelope.open_envelope(raw)['body'])
                require(ids.cid(item.payload) == b['payload_cid'] and ids.sha256(item.payload) == b['payload_digest'],
                        D.REFUSED_DIGEST)
                item = replace(item, staleness=accepted.staleness)
            return item
        # A fresh screen instance prevents mutable request-local callbacks from
        # crossing concurrent home/round builders.
        request_screen = FleetScreen(screen.ro, owner_policy=screen.owner_policy, fetch_blob=screen.fetch_blob,
            authenticate=authenticate, decode=screen.decode, payload_norm=screen.payload_norm,
            reference=screen.reference, source=screen.source)
        key = self.root_key(object_id)
        require(reads.partition.key(key) in reads.rows, D.REFUSED_RECEIPT, 'screen root omitted from cut')
        root = reads.decoded(key, S.RETENTION_ROOT)
        seen = screen.source.seen(reads)
        if root is None:
            require(seen == frozenset(), D.REFUSED_REPLAY, 'unrooted screen history')
            generation = 1
        else:
            prior_raw = self.blobs.get(root['cid'])
            require(ids.cid(prior_raw) == root['cid'] and ids.sha256(prior_raw) == root['source_decision'], D.REFUSED_DIGEST)
            prior = S.AGGREGATION_SET.decode(prior_raw)
            require(prior['object_id'] == object_id and prior['round_id'] < round_id, D.REFUSED_REPLAY)
            raw = self.blobs.get(prior['replay_history_cid'])
            require(ids.cid(raw) == prior['replay_history_cid'] and
                    raw == cbor.encode([[pid, digest] for pid, digest in sorted(seen)]), D.REFUSED_REPLAY)
            generation = root['term'] + 1
        result = request_screen.screen_set(packets, tx=tx, reads=reads, now_ms=now_ms)
        entries = []
        for item in result.accepted:
            c = item.contribution
            from mesh.control import txn as T
            extra = T.Txn(tx.p)
            snapshot = screen.source.snapshot(extra, reads, c.participant_id, c.incarnation, now_ms=now_ms)
            require(not extra.success, D.REFUSED_AUTH, 'screen source must only compare')
            tx.compares.extend(extra.compares)
            tx.guarded.extend(k for k in extra.guarded if k not in tx.guarded)
            probation = Fraction(int(snapshot.admission.eligible(now_ms, run_object=self.ro)), 1)
            reputation = Fraction(0, 1)
            if self.ro['weight_mode'] != 'reputation':
                reputation = _reputation_factor(self.ro['weight_mode'], None, None)
            elif snapshot.reputation is not None:
                r = REPUTATION_RECORD.decode(snapshot.reputation)
                reputation = _reputation_factor('reputation', r['score_num'], r['score_den'])
            if snapshot.ejected:
                reputation = Fraction(0, 1)
            row = dict(participant_id=c.participant_id, incarnation=c.incarnation, sequence=c.sequence,
                packet_digest=ids.sha256(item.raw), actual_tokens=c.actual_tokens, weight=item.weight)
            for name, factor in (('staleness', c.staleness), ('probation', probation), ('reputation', reputation)):
                row[name] = [factor.numerator, factor.denominator]
            S.aggregation_weight_entry(row)
            entries.append(row)
        # Snapshot authentication above still runs for each accepted member.
        # Its exact original compares often coincide with T2/T5/base guards.
        # Conjunction is idempotent; retain every DISTINCT guard under A0's
        # original transaction cap rather than charging duplicate predicates.
        accepted = cbor.encode(sorted({ids.cid(x.raw) for x in result.accepted}))
        history = cbor.encode([[pid, digest] for pid, digest in sorted(seen | frozenset(result.seen_additions))])
        require(len(history) <= self.ro['limits']['max_value_bytes'], D.REFUSED_LIMIT, 'screen history requires archive')
        dependencies = cbor.encode([dict(key=k, absent=True) if reads.get(k) is None else
            dict(key=k, value=reads.get(k).value, revision=reads.get(k).mod_revision, lease=reads.get(k).lease)
            for k in self.read_keys(packets, object_id)])
        inline = {}
        if 'cpu_ownership' in self.ro and object_id == '0' and round_id == 1 and root is None and not packets:
            # The first empty CPU plan contains its ORIGINAL read revisions.
            # Another head leader must receive these bytes before it can
            # publish the new dependency vector. Bind this small immutable
            # source to the same quorum record, rather than reconstruct it
            # from later revisions or depend on the publication leader's disk.
            inline = dict(inline_dependencies=dependencies)
        elif 'cpu_ownership' in self.ro and object_id == '0' and round_id == 2:
            # The trained head publisher can hold a different physical disk
            # from this writer. Preserve the exact guard cut and replay bytes
            # from this transaction alongside their content addresses.
            inline = dict(inline_dependencies=dependencies, inline_replay_history=history)
        raw = S.AGGREGATION_SET.encode(dict(v=1, **S.binding_of(self.ro), object_id=object_id,
            term=generation, round_id=round_id, policy_cid=screen.policy_cid,
            accepted_set_cid=ids.cid(accepted), accepted_set_digest=ids.sha256(accepted), entries=entries,
            decisions=cbor.decode(result.canonical_decisions()), replay_history_cid=ids.cid(history),
            source_generation=generation, source_revision=reads.revision, dependencies=ids.cid(dependencies),**inline))
        if inline:
            require(len(raw) <= min(32<<10,self.ro['limits']['max_value_bytes']),D.REFUSED_LIMIT,
                    'original CPU aggregation source exceeds existing control value budget')
        tx.row(key, reads.get(key))
        tx.compares[:] = list(dict.fromkeys(tx.compares))
        return OwnerSetPlan(result, raw, history, dependencies)

    def persist(self, plan, *, tx, reads, object_id, round_id):
        raw = plan.record
        record = S.AGGREGATION_SET.decode(raw)
        require((record['object_id'], record['round_id']) == (object_id, round_id), D.REFUSED_BINDING)
        accepted = cbor.encode(sorted({ids.cid(x.raw) for x in plan.result.accepted}))
        from mesh.runtime.fleet_native_opening_numerical import enabled
        if tx.p.domain == 'ownership' and enabled(self.ro):
            from mesh.runtime.native_aggregation_history import retain
            retain(tx, record, dependencies=plan.dependencies, accepted=accepted, replay=plan.replay)
        for payload in (plan.replay, plan.dependencies, accepted,
                        *[x.raw for x in plan.result.accepted], raw):
            require(self.blobs.put(payload) == ids.cid(payload), D.REFUSED_DIGEST)
        key = S.rest('aggregation', object_id, round_id)
        require(reads.partition.key(key) in reads.rows, D.REFUSED_RECEIPT, 'aggregation row omitted')
        tx.absent(key).put(key, raw)
        tx.put(self.root_key(object_id), S.RETENTION_ROOT.encode(dict(v=1, term=record['term'],
            object=object_id, root_kind='aggregation', cid=ids.cid(raw), source_decision=ids.sha256(raw),
            pin_generation=record['term'])))


class OwnerDiskBlobs:
    """CID-checked owner bytes on E's existing durable BackboneStore."""
    def __init__(self, disk, binding):
        self.disk, self.binding = disk, dict(binding)

    def put(self, raw):
        return self.disk.dyn_stage_blob(self.binding, 'owner', raw)

    def get(self, cid):
        raw = self.disk.dyn_read_blob(self.binding, cid)
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw


class OwnerHomeFactory:
    """Serial composition seam; reuses existing homes/elections and producers.

    Services supply certified per-home inputs after policy/source validation.
    No election, thread, lifecycle, store or numerical authority is invented.
    Missing producers keep that home unavailable.
    """
    def __init__(self, router, *, policy, disks, clocks, guard_for, trunk_inputs,
                 candidate_sources=None, set_consumers=None, expert_folds=None):
        from mesh.runtime.backbone.dyn_handlers.publication import OwnerPolicy
        require(callable(guard_for) and type(policy) is OwnerPolicy, D.REFUSED_POLICY)
        self.router, self.policy = router, policy
        self.disks, self.clocks, self.guard_for = disks, clocks, guard_for
        self.trunk_inputs = trunk_inputs
        self.candidate_sources, self.set_consumers, self.expert_folds = (
            candidate_sources or {}, set_consumers or {}, expert_folds or {})
        self._publications, self._trunks = {}, {}

    def publication(self, partition):
        from mesh.runtime.backbone.dyn_handlers.publication import PublicationService
        require(partition.domain == 'ownership', D.REFUSED_BINDING)
        if partition.label in self._publications:
            return self._publications[partition.label]
        home = self.router.publication_home(partition)
        label = partition.label
        require(label in self.disks and label in self.clocks and callable(getattr(self.clocks[label], 'sample', None)), D.RETRY_UNAVAILABLE,
                'per-home publication disk/clock unavailable')
        service = PublicationService(home.store, self.disks[label], S.lineage_binding(**S.binding_of(self.router.ro)),
            self.router.ro, committed_clock=self.clocks[label], owner_policy=self.policy,
            home=home, guard_factory=lambda: self.guard_for(partition, 'publication'),
            candidate_source=self.candidate_sources.get(label), fleet_screen=self.set_consumers.get(label),
            expert_fold=self.expert_folds.get(label))
        self._publications[label] = service
        return service

    def trunk(self, partition, *, frag):
        from mesh.runtime.backbone.dyn_handlers.trunk import TrunkRounds
        require(partition.domain == 'placement', D.REFUSED_BINDING)
        require(type(frag) is int and frag >= 0, D.REFUSED_BINDING)
        identity = partition.label, frag
        if identity in self._trunks:
            return self._trunks[identity]
        home = self.router.publication_home(partition)
        require(identity in self.trunk_inputs and partition.label in self.clocks,
                D.RETRY_UNAVAILABLE, 'certified F byte/work/norm inputs unavailable')
        inputs = self.trunk_inputs[identity]
        service = TrunkRounds(home.store, partition, S.lineage_binding(**S.binding_of(self.router.ro)),
            self.guard_for(partition, f'home-{frag}'), self.router.ro, owner_policy=self.policy,
            blobs=inputs['blobs'], resolve_key=inputs['resolve_key'], work_proof=inputs['work_proof'],
            payload_norm=inputs['payload_norm'], allocation_clock=self.clocks[partition.label], home=home,
            sign_outcome_proof=inputs['sign_outcome_proof'], set_consumer=self.set_consumers.get(partition.label),
            full_source=inputs.get('full_source'))
        self._trunks[identity] = service
        return service
