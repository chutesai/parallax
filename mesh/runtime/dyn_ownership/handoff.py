"""Exact donor cut and target installation at the owner-lane fold boundary."""

from dataclasses import dataclass

import torch

from mesh.control import schema as S, txn as T
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.runtime.fleet_formats import adapters as formats
from mesh.runtime.fleet_formats import tensors as typed
from mesh.runtime.promotion_adoption import (
    BLOCK_COMPONENTS, BlockInstallState, FailoverNodeAbort,
    HEAD_RECORD, _prepare_block_ready, build_block_manifest,
)
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D

from .state import export_slot, install_slot, pack, unpack, require
from .exact import HandoffAttempt, validate_exact_state as validate_exact_state


def require_exact_rank_count(manifest, rank_count):
    entries = [e for e in manifest['expected_by_n'] if e['rank_count'] == rank_count]
    if len(entries) != 1:
        raise FailoverNodeAbort('target N absent from expected_by_n; no exact install')
    return tuple(entries[0]['digests'])


def _master_bytes(masters):
    require(bool(masters) and all(t.dtype == torch.float32 for t in masters.values()),
            'exact masters must already be FP32; conversion is forbidden')
    return cbor.encode([dict(projection=p, shape=list(t.shape), fp32=t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                        for p, t in sorted(masters.items())])


def slot_payload(state, layer, expert):
    # The neutral parser rejects duplicate projections, dtype/length drift and
    # noncanonical order before a tensor is allocated or a bank is touched.
    return unpack(typed.pack(formats.slot_values(state, layer, expert)))


@dataclass(frozen=True)
class DonorCut:
    head_bytes: bytes
    binding_bytes: bytes
    state: BlockInstallState
    source_own_term: int

    @classmethod
    def from_rows(cls, *, geometry, block, head_bytes, binding, rows, router_balancing, source_own_term,
                  bookkeeping=None):
        binding = S.binding_of(binding)
        head = HEAD_RECORD.decode(head_bytes)
        require(head['block'] == block, 'donor cut block differs', D.REFUSED_BINDING)
        require(set(rows) == {(l, e) for b, l, e in geometry.slots if b == block},
                'exact donor rows must cover the complete block')
        vector = cbor.encode(head['consumed_vector'])
        require(geometry.record_version == 1 or bookkeeping is not None,
                "rank-one capture requires independent intake ledgers", D.REFUSED_RECEIPT)
        if bookkeeping is not None:
            require(type(bookkeeping) is dict and set(bookkeeping) ==
                    {'consumed_sequences', 'evidence_watermarks'}, 'two independent intake ledgers required')
            require(all(type(raw) is bytes and raw == vector for raw in bookkeeping.values()),
                    'actual donor intake differs from committed cut', D.REFUSED_DIGEST)
        lineage = cbor.encode(dict(
            **binding, block=block, head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
        state = formats.create_block(geometry=geometry, block=block,
            slots={slot: typed.unpack(pack(payload)) for slot, payload in rows.items()},
            router_balancing=typed.unpack(pack(router_balancing)), publication_lineage=lineage,
            consumed_vector=vector, bookkeeping_vector=None if bookkeeping is None else
                bookkeeping['evidence_watermarks'], state_type=BlockInstallState)
        # E4-1: the manifest binds the committed head term. The independent
        # ACTIVE own term pins only T-13 and stop_after_commit, including T-15.
        require(type(source_own_term) is int and source_own_term >= head['term'],
                'donor cut requires its current ACTIVE own term', D.REFUSED_TERM)
        return cls(head_bytes, cbor.encode(binding), state, source_own_term)

    @classmethod
    def capture(cls, coordinator, *, geometry, block, binding, head_bytes, local_head_bytes,
                router_balancing, run_object, source_own_term, bridge=None, bookkeeping=None):
        """Single-rank component seam; gather_donor_cut is the N-rank caller."""
        run = S.RUN_OBJECTS.validate(run_object)
        coordinator.optimizer.drain_owner_lane(timeout_s=run['timing']['T_coll'] / 1000)
        require(head_bytes == local_head_bytes, 'unpublished local fold is not the committed cut', D.REFUSED_DIGEST)
        rows = {(l, e): export_slot(coordinator, runtime_index(coordinator, l), e, bridge=bridge)
                for b, l, e in geometry.slots if b == block}
        return cls.from_rows(geometry=geometry, block=block, binding=binding, head_bytes=head_bytes,
                             rows=rows, router_balancing=router_balancing, source_own_term=source_own_term, bookkeeping=bookkeeping)

    def manifest(self, seed, *, run_object=None):
        head = HEAD_RECORD.decode(self.head_bytes)
        return build_block_manifest(self.state, binding=cbor.decode(self.binding_bytes), term=head['term'],
                                    cut_fold_seq=head['fold_seq'], consumed_vector_cid=head['consumed_vector_cid'], seed=seed, run_object=run_object)

    def stop_after_commit(self, coordinator, own_bytes, *, donor_pid, donor_inc, run_object):
        """HANDOFF is a fold fence, never a withdrawal or a grant-part abort.

        Keep warm tensors until sealed or aborted. Routing and T-23's exact
        ACTIVE/own-term compare prevent every later donor fold for this block.
        """
        own = OWN_ROW.decode(own_bytes)
        require(own['state'] == 'HANDOFF' and own['block'] == self.state.block
                and own['term'] == self.source_own_term + 1
                and (own['holder_pid'], own['holder_inc']) == (donor_pid, donor_inc),
                'donor stop requires committed HANDOFF', D.REFUSED_STATE)
        coordinator.optimizer.drain_owner_lane(timeout_s=run_object['timing']['T_coll'] / 1000)
        stopped = getattr(coordinator, '_handoff_stopped_slots', {})
        for b, layer, expert in self.state.geometry.slots:
            if b == self.state.block:
                stopped[(layer, expert)] = own['term']
        coordinator._handoff_stopped_slots = stopped
        coordinator.optimizer._handoff_fold_guard = coordinator._require_runtime_fold


def donor_fold_allowed(coordinator, runtime_index, expert_id):
    """A cached ACTIVE snapshot cannot reopen a committed donor fold fence."""
    runtime = coordinator.runtimes[runtime_index]
    stopped = getattr(coordinator, '_handoff_stopped_slots', {}).get((runtime.layer_ordinal, expert_id))
    if stopped is None:
        return True
    from mesh.runtime.active_assignment import active_assignment
    from mesh.runtime.owner_assignment import BlockAssignment
    current = active_assignment()
    if not isinstance(current, BlockAssignment):
        return False
    own = current.own(current.geometry.block_of(expert_id, runtime.layer_ordinal))
    return own['state'] == 'ACTIVE' and own['term'] > stopped


def runtime_index(coordinator, layer):
    indices = [i for i, r in enumerate(coordinator.runtimes) if r.layer_ordinal == layer]
    require(len(indices) == 1, 'handoff layer must resolve to exactly one runtime', D.REFUSED_BINDING)
    return indices[0]


def require_donor_fold(coordinator, runtime_index, expert_id):
    require(donor_fold_allowed(coordinator, runtime_index, expert_id),
            'donor stopped folding at HANDOFF commit', D.REFUSED_STATE)


def prepare_handoff_ready(lockstep, **kwargs):
    """L4: load SEALED attempt, verify manifest, exact install/readback, sign READY.

    prepare_state MUST load VerifiedBlockManifest using the donor key and the
    committed cut HeadRecord.term pinned by T-14. Actor
    activation is a separate T-16 operation.
    """
    if lockstep.world_size != kwargs['run_object']['rank_count']:
        raise FailoverNodeAbort('target N differs from seal; no exact install')
    try:
        return _prepare_block_ready(lockstep, attempt_type=HandoffAttempt, **kwargs)
    except Exception as exc:
        if isinstance(exc, FailoverNodeAbort):
            raise
        raise FailoverNodeAbort('exact handoff rank verification failed; whole node abort required') from exc


def collective_rows(lockstep, *, slots, export, run_object):
    """One all-gather per sorted slot, with a single source row, on this node.

    Model tensor bytes use the data collective, not the control-value limit.
    TorchBroadcast's process group must have the sealed T_coll timeout. Missing
    or duplicate source, a stopped rank or divergent readback aborts the node.
    """
    run = S.RUN_OBJECTS.validate(run_object)
    require(lockstep.world_size == run['rank_count'], 'collective N differs from seal')
    require(getattr(lockstep.transport, 'collective_timeout_ms', None) == run['timing']['T_coll'],
            'collective timeout differs from seal', D.REFUSED_BINDING)
    result = {}
    try:
        for slot in sorted(slots):
            try:
                value = export(slot)
                fact = dict(ok=True) if value is None else dict(ok=True, row=pack(value))
            except Exception as exc:
                fact = dict(ok=False, detail=str(exc))
            gathered = lockstep.transport.gather_bytes(cbor.encode(fact))
            facts = [cbor.decode(v) for v in gathered]
            if len(facts) != run['rank_count'] or not all(f['ok'] for f in facts):
                raise FailoverNodeAbort('owner row export failed on a rank')
            rows = [f['row'] for f in facts if 'row' in f]
            if len(rows) != 1:
                raise FailoverNodeAbort('owner row must have exactly one source rank')
            result[slot] = unpack(rows[0])
        return result
    except Exception as exc:
        if isinstance(exc, FailoverNodeAbort):
            raise
        raise FailoverNodeAbort('owner row collective failed; whole node abort required') from exc


def gather_donor_cut(lockstep, coordinator, **kwargs):
    try:
        return _gather_donor_cut(lockstep, coordinator, **kwargs)
    except Exception as exc:
        if isinstance(exc, FailoverNodeAbort):
            raise
        raise FailoverNodeAbort('donor cut collective failed; whole node abort required') from exc


def _gather_donor_cut(lockstep, coordinator, *, geometry, block, head_bytes, local_head_bytes,
                     binding, router_balancing, run_object, source_own_term, bridge=None, bookkeeping=None):
    """L4 call at fold boundary, after final publication commit, before T-13.

    All ranks pin the identical committed head and reject a locally unpublished
    fold. No mailbox redelivery occurs: the consumed vector is copied verbatim.
    """
    limit = min(run_object['limits']['max_value_bytes'], T.MAX_VALUE_BYTES)
    pinned = lockstep.snapshot_cbor(dict(head=head_bytes, binding=binding, source_own_term=source_own_term) if lockstep.is_leader else None,
                                     max_bytes=limit)
    if not lockstep.sync(pinned == dict(head=head_bytes, binding=binding, source_own_term=source_own_term) and head_bytes == local_head_bytes):
        raise FailoverNodeAbort('ranks disagree on last committed donor cut')
    coordinator.optimizer.drain_owner_lane(timeout_s=run_object['timing']['T_coll'] / 1000)
    slots = [(l, e) for b, l, e in geometry.slots if b == block]
    def export(slot):
        l, e = slot
        index = runtime_index(coordinator, l)
        return export_slot(coordinator, index, e, bridge=bridge) if e in coordinator.runtimes[index].owner_expert_ids else None
    rows = collective_rows(lockstep, slots=slots, export=export, run_object=run_object)
    cut = DonorCut.from_rows(geometry=geometry, block=block, head_bytes=head_bytes, binding=binding,
                             rows=rows, router_balancing=router_balancing, source_own_term=source_own_term,
                             bookkeeping=bookkeeping)
    if not lockstep.sync(all(d == cut.state.state_digest for d in
                            lockstep.gather_cbor(cut.state.state_digest, max_bytes=limit))):
        raise FailoverNodeAbort('donor manifests diverged')
    return cut


def install_exact_slice(coordinator, state, slots, *, bridge=None, install_router, read_router,
                        preflight=None, install_intake=None, read_intake=None, preserve_identical_slots=False):
    """Install every warm component; return digest computed from tensor readback.

    L4 intake must install the block-wide consumed vector saved below before
    enabling evidence, then activate T-16; the parked bytes alone enable nothing.
    """
    slots = tuple(slots)
    slices = state.geometry.rank_slices((state.block,))
    ranks = [rank for rank, selected in enumerate(slices) if selected == slots]
    require(bool(ranks), 'install slice differs from sealed geometry')
    if preflight is not None:
        preflight(state)
    # Decode and check every local row before the first mutation. The fleet
    # provider adds independently pinned layouts for the entire block on every rank.
    from .state import preflight_slot
    payloads = {}
    for _, layer, expert in slots:
        payload = slot_payload(state, layer, expert)
        index = runtime_index(coordinator, layer)
        preflight_slot(coordinator, index, expert, payload, bridge=bridge)
        payloads[layer, expert] = payload
    globals_ = {}
    for name in ('consumed_sequences', 'evidence_watermarks', 'publication_lineage', 'router_balancing'):
        data = next(data for l, e, data in state._rows(state.component(name)) if l is None)
        globals_[name] = data
    router = unpack(globals_['router_balancing'])
    require((install_intake is None) == (read_intake is None), 'intake install/read hooks must be paired')
    require(not getattr(coordinator, '_ownership_tainted', False), 'tainted ownership state cannot install', D.REFUSED_STATE)
    try:
        for (layer, expert), payload in payloads.items():
            index = runtime_index(coordinator, layer)
            # Reimporting a cold slot can materialize absent Adam rows and
            # reorder bridge restart entries. Preserve the independently
            # restored layout only after comparing the whole physical slot.
            if preserve_identical_slots and expert in coordinator.runtimes[index].owner_expert_ids:
                if pack(export_slot(coordinator, index, expert, bridge=bridge)) == pack(payload):
                    continue
            install_slot(coordinator, index, expert, payload, bridge=bridge)
        install_router(state.block, router)
        require(pack(read_router(state.block)) == pack(router), 'router/balancing readback mismatch', D.REFUSED_DIGEST)
        if install_intake is not None:
            intake = {name: data for name, data in globals_.items() if name != 'router_balancing'}
            install_intake(state.block, dict(intake))
            require(read_intake(state.block) == intake, 'intake readback mismatch', D.REFUSED_DIGEST)
        # Rebuild the actual positional digest from resident rows and hook readback;
        # returning the expected digest would hide mutation by a later install hook.
        selected = {(l, e) for _, l, e in slots}
        rows = {slot: export_slot(coordinator, runtime_index(coordinator, slot[0]), slot[1], bridge=bridge)
                for slot in selected}
        parts = []
        for name in BLOCK_COMPONENTS:
            actual = []
            for layer, expert, data in state._rows(state.component(name)):
                if layer is None:
                    data = pack(read_router(state.block)) if name == 'router_balancing' else globals_[name]
                    if read_intake is not None and name != 'router_balancing':
                        data = read_intake(state.block)[name]
                    actual.append((None, None, data))
                elif (layer, expert) in selected:
                    value = rows[layer, expert][name]
                    actual.append((layer, expert, _master_bytes(value) if name == 'fp32_masters' else pack(value)))
            parts.append(dict(name=name, bytes=state._encode_rows(actual)))
        digest = ids.sha256(cbor.encode(parts))
        require(digest == state.rank_digests()[ranks[0]], 'full rank readback differs', D.REFUSED_DIGEST)
        if not hasattr(coordinator, '_ownership_block_state'):
            coordinator._ownership_block_state = {}
        coordinator._ownership_block_state[state.block] = globals_
        return digest
    except BaseException:
        coordinator._ownership_tainted = True
        # Keep rows until the collective reports failure. No old rank may
        # release before its peers stop. The taint latch blocks every further
        # ownership export/install; the supervisor must discard the whole box.
        raise
