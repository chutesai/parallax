"""Prospective CUDA owner fold using the ORIGINAL main numerical machinery.

Only a single layer's staging objects are constructed. Their banks, masters,
moments and bridge rows are independent of the learner. Main's own fold,
MEXP creation, receiver preparation, installation and exact slot readback run
on these objects. Returning the result neither issues it nor mutates a live
owner; E's original admission, canonical proof and durability remain required.
"""
from copy import deepcopy
from dataclasses import asdict
import math
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def fork_layer(owner, index, expert, original, boundary):
    """Restore one actual main runtime/optimizer from the complete physical row.

    The original constructor requires every expert in a layer to be resident.
    Do not weaken that invariant or create a partial-bank runtime. Frozen banks
    for this ONE layer are copied, along with only its real owner master rows.
    Hardware memory fit for this staging is deliberately still unmeasured.
    """
    import torch
    from mesh.model.moe_offload import OffloadedExpertState
    from mesh.model.federated_relora import (FederatedReLoRALayerRuntime,
        FederatedReLoRAAdamW, FederatedReLoRACoordinator, _resident_code_row)
    from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
    from mesh.runtime.dyn_ownership.state import install_slot, unpack

    source = owner.coordinator.runtimes[index]
    state = source.state
    require(source.world_size == owner.coordinator.world_size == 128 and
        owner.coordinator.local_group_size == 1 and expert in source.owner_expert_ids,
        D.REFUSED_BINDING, 'native fold requires the actual one-rank main owner')
    boundary()
    def codes(projection):
        # Read through main's real compact/int8 source reader. Every returned
        # stack owns its bytes; install_slot must never write a learner alias.
        return torch.stack([_resident_code_row(state, i, projection)
            for i in range(len(state.expert_ids))])
    def masters(projection):
        values = getattr(state, 'masters_dn' if projection == 'down' else 'masters_'+projection)
        return {k: v.detach().clone() for k, v in values.items()}
    gate = {} if not source.has_gate else dict(t_gate=codes('gate'), a_gate=state.a_gate.clone(),
        masters_gate=masters('gate'))
    bank = OffloadedExpertState(layer_key=state.layer_key, expert_ids=list(state.expert_ids),
        n_routed_experts=state.n_routed_experts, t_up=codes('up'), t_dn=codes('down'),
        a_up=state.a_up.clone(), a_dn=state.a_dn.clone(), masters_up=masters('up'),
        masters_dn=masters('down'), train_wgrads=False, owned_lids=set(state.owned_lids),
        need_step_buffers=False, **gate)
    # Main's runtime seeds temporary heads. The received target row replaces
    # ALL those target bytes below. Even temporary seeding must not advance
    # the live learner's original CPU/CUDA RNG trajectory.
    devices = [state.device.index if state.device.index is not None else torch.cuda.current_device()] \
        if state.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        runtime = FederatedReLoRALayerRuntime(state=bank, layer_ordinal=source.layer_ordinal,
            composer_id=source.composer_id, world_size=source.world_size, config=deepcopy(source.config))
        optimizer = FederatedReLoRAAdamW([runtime], runtime.config)
        coordinator = FederatedReLoRACoordinator([runtime], optimizer,
            composer_id=source.composer_id, world_size=source.world_size)
        bridge = FederatedReLoRAAsyncBridge(coordinator, run_id=owner.bridge.run_id,
            membership_epoch=owner.bridge.membership_epoch)
    boundary()
    # This is the EXISTING exact full-state installer and repeated readback,
    # including all owner/adapter moments, anchors, cadence and bridge ledgers.
    install_slot(coordinator, 0, expert, unpack(V.pack(original)), bridge=bridge)
    boundary()
    return coordinator, bridge


def prepare(owner, source, assignment, *, key, evidence, source_step, activation_step,
            update_id, min_participants=None, required_participants=None, boundary=lambda: None, deadline=None):
    """Numerical preparation only, over the original authenticated physical cut."""
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.dyn_ownership.handoff import runtime_index
    from mesh.runtime.dyn_ownership.state import export_slot, pack
    from mesh.model.federated_relora_async import AsyncOwnerFoldResult
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.runtime.promotion_adoption import BlockInstallState
    from mesh.participant.backends.mlx_native.owner_fold import (PreparedOwnerFold, preflight_absolute)
    from mesh.participant.backends.mlx_native.owner_round import preflight

    require(type(source) is BlockInstallState and type(assignment) is BlockAssignment and
        source.geometry == owner.geometry, D.REFUSED_BINDING)
    require(owner.fold_policy is not None and owner.fold_policy['membership_epoch'] == owner.bridge.membership_epoch,
        D.REFUSED_POLICY, 'independently signed native Spark round source required')
    end = (time.monotonic()+owner.run['limits']['active_workflow_budget_ms']/1000
        if deadline is None else deadline)
    require(type(end) in (int,float) and math.isfinite(end), D.REFUSED_DEADLINE)
    require(time.monotonic() < end, D.REFUSED_DEADLINE)
    from mesh.runtime.fleet_native_quantizer import check as check_quantizer
    margin = owner.fold_policy.get('hysteresis')
    original_boundary = boundary
    def boundary():
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        original_boundary()
        if margin is not None:
            check_quantizer(margin)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
    require(type(key) is ExpertStateKey and type(key.layer_index) is int and type(key.expert_id) is int and
        (key.layer_index, key.expert_id) in owner.templates and
        assignment.geometry == owner.geometry and assignment.binding == S.binding_of(owner.run), D.REFUSED_BINDING)
    index = runtime_index(owner.coordinator, key.layer_index)
    runtime = owner.coordinator.runtimes[index]
    require(type(evidence) is tuple and len(evidence) == 128 and
        assignment.physical_owner(key.expert_id, layer_index=key.layer_index) == runtime.composer_id and
        assignment.geometry.block_of(key.expert_id, key.layer_index) == source.block, D.REFUSED_BINDING)
    present = {i for i, a in enumerate(evidence) if a is not None}
    required = set() if required_participants is None else required_participants
    minimum = 128 if min_participants is None else min_participants
    require(type(required) in (set, frozenset) and all(type(i) is int and 0 <= i < 128 for i in required) and
        type(minimum) is int and 1 <= minimum <= 128 and len(present) >= minimum and
        required <= present and runtime.composer_id in present, D.REFUSED_CAPACITY)
    original = A.slot_values(source, key.layer_index, key.expert_id)
    require(pack(export_slot(owner.coordinator,index,key.expert_id,bridge=owner.bridge)) == V.pack(original),
        D.REFUSED_DIGEST, 'native Spark round source differs from the actual complete owner row')
    current = owner.bridge.read_authoritative_state(runtime_index=index, expert_id=key.expert_id,
        force_checksum=True)
    expected = dict(run_id=owner.run['run_id'], key=key, membership_epoch=owner.bridge.membership_epoch,
        base_version=current.base_version, checksum=current.checksum, adapter_scaling=runtime.config.adapter_scaling,
        rank=runtime.rank, width=runtime.d_in, hidden=runtime.inter)
    for composer in sorted(present):
        m = preflight_absolute(evidence[composer], **expected)
        require(m.composer_id == composer, D.REFUSED_BINDING)
    round_ = preflight(original, evidence, key=key, source_step=source_step,
        activation_step=activation_step, update_id=update_id)
    # All source identities, the full roster and every replay ledger precede
    # staging allocation. Device math is main's unchanged fold implementation.
    coordinator, bridge = fork_layer(owner, index, key.expert_id, original, boundary)
    boundary()
    result = bridge.commit_evidence_cohort(key=key, evidence=evidence, source_step=source_step,
        activation_step=activation_step, update_id=update_id, min_participants=min_participants,
        required_participants=required_participants)
    require(type(result) is AsyncOwnerFoldResult and
        tuple(result.contribution_sequences.tolist()) == round_.sequences,
        D.REFUSED_CAPACITY, 'native prospective fold must retain the exact original admitted roster')
    boundary()
    # Main's ordinary fold separates MEXP issuance from installation. Perform
    # that same installation on the staging runtime, then export its ACTUAL
    # complete physical warm row. No manually fabricated versions or anchors.
    prepared = bridge.prepare_artifact(result.artifact)
    while not prepared.is_ready():
        boundary()
        time.sleep(min(.01,max(0,end-time.monotonic())))
    boundary()
    bridge.apply_prepared(prepared)
    boundary()
    row = export_slot(coordinator, 0, key.expert_id, bridge=bridge)
    require(pack(row) == pack(export_slot(coordinator, 0, key.expert_id, bridge=bridge)), D.REFUSED_DIGEST)
    from mesh.runtime.native_fold_intake import spark as capture_intake
    intake = capture_intake(bridge, key)
    boundary()
    # Ensure runtime construction and main's install kept CPU RNG unchanged;
    # install restarts may consume RNG too, so the outer caller isolates the
    # ENTIRE numerical preparation, not merely constructor seeding.
    return PreparedOwnerFold(source, {(key.layer_index,key.expert_id):V.unpack(pack(row))},
        ids.sha256(V.pack(dict(config=asdict(runtime.config),fold=owner.fold_policy))),
        round=round_, artifact=result.artifact, intake=intake)
