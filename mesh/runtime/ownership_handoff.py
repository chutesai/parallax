"""Runtime block state transfer, failover reconstruction, and epoch transition (s56_own).

Handles both planned warm handoffs (zero folds lost: exact fp32 masters + Fleet Muon
momentum + published ternary bank transferred and verified by SHA-256 digest) and
ungraceful owner-death failovers (zero published folds lost: cold fp32 masters
reconstructed from the verified last published EVL ternary state with momentum reset
and 5-fold ramp).
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from typing import Any

import torch

from mesh.control.ownership_epoch import ZERO_STATE_DIGEST, VerifiedOwnershipEpoch
from mesh.model.federated_relora import (
    _resident_code_row,
    reconstruct_owner_masters,
)
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.dyn_ownership.state import pack as _typed_pack, unpack as _typed_unpack
from mesh.runtime.federated_relora_state import federated_expert_state_checksum
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger(__name__)

BUNDLE_VERSION = 1


def _require(cond: bool, status: D, msg: str) -> None:
    if not cond:
        raise DynError(status, msg)


def _runtime_index_for_layer(coordinator: Any, layer_ordinal: int) -> int:
    matches = [i for i, rt in enumerate(coordinator.runtimes) if int(rt.layer_ordinal) == int(layer_ordinal)]
    _require(len(matches) == 1, D.REFUSED_BINDING, f"layer {layer_ordinal} did not map to unique runtime")
    return matches[0]


def _block_slots(geometry: BlockGeometry, block: int) -> tuple[tuple[int, int], ...]:
    slots = tuple((int(layer), int(expert)) for b, layer, expert in geometry.slots if int(b) == int(block))
    _require(bool(slots), D.REFUSED_BINDING, f"geometry has no slots for block {block}")
    return slots


def _slot_ternary_checksum(runtime: Any, expert_id: int) -> str:
    state = runtime.state
    lid = state.lid_of[int(expert_id)]
    proj_names = getattr(runtime, "projection_names", ("up", "gate", "down") if getattr(runtime, "has_gate", False) else ("up", "down"))
    code_parts: list[torch.Tensor] = []
    alpha_parts: list[torch.Tensor] = []
    for proj in proj_names:
        code_parts.append(_resident_code_row(state, lid, proj).detach().cpu().reshape(-1))
        a_attr = "a_dn" if proj == "down" else f"a_{proj}"
        alpha_parts.append(getattr(state, a_attr)[lid].detach().cpu().reshape(-1))
    codes = torch.cat(code_parts, dim=0)
    alphas = torch.cat(alpha_parts, dim=0)
    carry = None
    pack_carry = getattr(runtime, "pack_carry_rows", None)
    if callable(pack_carry):
        carry = pack_carry([int(expert_id)])[0]
    return str(
        federated_expert_state_checksum(
            codes,
            alphas,
            carry,
            scale_version=int(runtime.scale_versions[expert_id]),
            scale_rows=getattr(runtime, "scale_rows", None),
        )
    )


def evl_block_snapshot_digest(
    entries_by_slot: Mapping[tuple[int, int], tuple[int, str] | tuple[int, int, str]],
    geometry: BlockGeometry,
    block: int,
) -> bytes:
    """Canonical non-zero SHA-256 digest binding the last published EVL state for ``block``.

    ``entries_by_slot`` maps ``(layer_ordinal, expert_id) -> (base_version, checksum)``
    (or 3-tuple ``(base_version, scale_version, checksum)``; ``checksum`` already
    cryptographically binds ``codes``, ``alphas``, ``carry``, and ``scale_version``).
    Always returns a real non-zero SHA-256 digest (even when every expert is at version 0),
    so validators never sign an all-zero digest for planned or failover transitions.
    """
    slots = _block_slots(geometry, block)
    rows: list[list[Any]] = []
    for layer, expert in slots:
        entry = entries_by_slot.get((layer, expert))
        if entry is None:
            bv, csum = 0, ""
        elif len(entry) == 2:
            bv, csum = int(entry[0]), str(entry[1])
        else:
            bv, csum = int(entry[0]), str(entry[2])
        rows.append([layer, expert, bv, csum])
    return hashlib.sha256(cbor.encode({"v": 1, "block": int(block), "slots": rows})).digest()


def resident_block_snapshot_digest(
    coordinator: Any,
    geometry: BlockGeometry,
    block: int,
) -> bytes:
    """Compute ``evl_block_snapshot_digest`` from a coordinator's resident ternary bank."""
    entries: dict[tuple[int, int], tuple[int, str]] = {}
    for layer, expert in _block_slots(geometry, block):
        r_idx = _runtime_index_for_layer(coordinator, layer)
        rt = coordinator.runtimes[r_idx]
        bv = int(rt.base_versions[expert])
        csum = _slot_ternary_checksum(rt, expert) if bv > 0 else ""
        entries[(layer, expert)] = (bv, csum)
    return evl_block_snapshot_digest(entries, geometry, block)


@torch.no_grad()
def export_block_state_bundle(
    coordinator: Any,
    geometry: BlockGeometry,
    block: int,
    *,
    run_id: str,
    epoch: int,
    controller: Any | None = None,
) -> tuple[bytes, bytes]:
    """Export canonical warm owner state (including pending inbox evidence) for ``block``
    at a drained optimizer boundary.

    Returns ``(bundle_bytes, sha256_digest)``.
    """
    if hasattr(coordinator, "optimizer") and hasattr(coordinator.optimizer, "drain_owner_lane"):
        coordinator.optimizer.drain_owner_lane()
    if hasattr(coordinator, "_fence_owner_masters"):
        coordinator._fence_owner_masters()
    slots = _block_slots(geometry, block)
    slot_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    for layer, expert in slots:
        r_idx = _runtime_index_for_layer(coordinator, layer)
        rt = coordinator.runtimes[r_idx]
        _require(expert in rt.owner_expert_ids, D.REFUSED_STATE, f"donor does not own layer={layer} expert={expert}")
        state = rt.state
        lid = state.lid_of[expert]
        masters: dict[str, torch.Tensor] = {
            "up": state.masters_up[lid].detach().float().cpu().contiguous().clone(),
            "down": state.masters_dn[lid].detach().float().cpu().contiguous().clone(),
        }
        if getattr(rt, "has_gate", False):
            masters["gate"] = state.masters_gate[lid].detach().float().cpu().contiguous().clone()

        bank: dict[str, Any] = {
            "t_up": _resident_code_row(state, lid, "up").detach().cpu().contiguous().clone(),
            "t_dn": _resident_code_row(state, lid, "down").detach().cpu().contiguous().clone(),
            "a_up": state.a_up[lid].detach().cpu().contiguous().clone(),
            "a_dn": state.a_dn[lid].detach().cpu().contiguous().clone(),
            "base_version": int(rt.base_versions[expert]),
            "scale_version": int(rt.scale_versions[expert]),
            "checksum": _slot_ternary_checksum(rt, expert),
        }
        if getattr(rt, "has_gate", False):
            bank["t_gate"] = _resident_code_row(state, lid, "gate").detach().cpu().contiguous().clone()
            bank["a_gate"] = state.a_gate[lid].detach().cpu().contiguous().clone()

        key = (r_idx, expert)
        pending_ev: list[bytes] = []
        inbox = getattr(controller, "evidence_inbox", None) if controller is not None else None
        if inbox is not None and hasattr(inbox, "export_key_evidence"):
            try:
                pending_ev = list(inbox.export_key_evidence(ExpertStateKey(layer, expert)))
            except Exception:
                pending_ev = []
        slot_payloads[(layer, expert)] = {
            "fp32_masters": masters,
            "bank": bank,
            "fleet_muon_state": getattr(coordinator, "fleet_muon_state", {}).get(key),
            "fold_muon_meta": getattr(coordinator, "_fold_muon_meta", {}).get(key),
            "owner_outer_momentum": getattr(coordinator, "owner_outer_momentum", {}).get(key),
            "pending_evidence": pending_ev,
        }

    record = {
        "v": BUNDLE_VERSION,
        "run_id": str(run_id),
        "epoch": int(epoch),
        "block": int(block),
        "slots": slot_payloads,
    }
    raw = _typed_pack(record)
    return raw, hashlib.sha256(raw).digest()


def verify_block_state_bundle(
    bundle_bytes: bytes,
    expected_digest: bytes,
    geometry: BlockGeometry,
    block: int,
    *,
    run_id: str,
    epoch: int,
) -> dict[str, Any]:
    """Verify exact SHA-256 digest and structural coverage of a planned handoff bundle."""
    _require(isinstance(bundle_bytes, (bytes, bytearray)) and len(bundle_bytes) > 0, D.REFUSED_DIGEST, "empty handoff bundle")
    _require(isinstance(expected_digest, (bytes, bytearray)) and len(expected_digest) == 32, D.REFUSED_DIGEST, "invalid expected handoff digest")
    actual_digest = hashlib.sha256(bytes(bundle_bytes)).digest()
    _require(actual_digest == bytes(expected_digest), D.REFUSED_DIGEST, "handoff bundle digest mismatch")
    decoded = _typed_unpack(bytes(bundle_bytes))
    _require(
        isinstance(decoded, dict)
        and decoded.get("v") == BUNDLE_VERSION
        and decoded.get("run_id") == str(run_id)
        and int(decoded.get("epoch", -1)) == int(epoch)
        and int(decoded.get("block", -1)) == int(block),
        D.REFUSED_BINDING,
        "handoff bundle metadata disagrees with epoch/block",
    )
    expected_slots = set(_block_slots(geometry, block))
    slots = decoded.get("slots")
    _require(isinstance(slots, dict) and set(slots) == expected_slots, D.REFUSED_BINDING, "handoff bundle slot set differs from geometry")
    for slot, payload in slots.items():
        _require(
            isinstance(payload, dict) and "fp32_masters" in payload and "bank" in payload,
            D.RECORD_REJECTED,
            f"handoff bundle missing state for slot {slot}",
        )
        masters = payload["fp32_masters"]
        _require(
            isinstance(masters, dict)
            and {"up", "down"} <= set(masters)
            and all(isinstance(t, torch.Tensor) and t.dtype == torch.float32 and bool(torch.isfinite(t).all()) for t in masters.values()),
            D.RECORD_REJECTED,
            f"handoff bundle invalid fp32 masters for slot {slot}",
        )
    return decoded


def _install_published_bank_if_newer(runtime: Any, expert_id: int, bank: Mapping[str, Any]) -> bool:
    """Advance resident ternary bank to ``bank`` if ``bank`` is newer (or equal with matching version)."""
    donor_bv = int(bank["base_version"])
    donor_sv = int(bank["scale_version"])
    local_bv = int(runtime.base_versions[expert_id])
    local_sv = int(runtime.scale_versions[expert_id])
    if (donor_bv, donor_sv) <= (local_bv, local_sv):
        return False
    state = runtime.state
    lid = state.lid_of[int(expert_id)]
    t_up = bank["t_up"]
    t_dn = bank["t_dn"]
    a_up = bank["a_up"]
    a_dn = bank["a_dn"]
    if hasattr(state, "install_ternary_row"):
        state.install_ternary_row(
            lid,
            t_up=t_up,
            t_dn=t_dn,
            a_up=a_up,
            a_dn=a_dn,
            t_gate=bank.get("t_gate"),
            a_gate=bank.get("a_gate"),
        )
    else:
        if getattr(state, "t_up", None) is not None and state.t_up.numel() > 0:
            state.t_up[lid].copy_(t_up.to(device=state.t_up.device, dtype=state.t_up.dtype))
        if getattr(state, "t_dn", None) is not None and state.t_dn.numel() > 0:
            state.t_dn[lid].copy_(t_dn.to(device=state.t_dn.device, dtype=state.t_dn.dtype))
        state.a_up[lid].copy_(a_up.to(device=state.a_up.device, dtype=state.a_up.dtype))
        state.a_dn[lid].copy_(a_dn.to(device=state.a_dn.device, dtype=state.a_dn.dtype))
        if getattr(runtime, "has_gate", False) and "t_gate" in bank:
            if getattr(state, "t_gate", None) is not None and state.t_gate.numel() > 0:
                state.t_gate[lid].copy_(bank["t_gate"].to(device=state.t_gate.device, dtype=state.t_gate.dtype))
            state.a_gate[lid].copy_(bank["a_gate"].to(device=state.a_gate.device, dtype=state.a_gate.dtype))
    runtime.base_versions[expert_id] = donor_bv
    runtime.scale_versions[expert_id] = donor_sv
    return True


def _restore_coord_slot_state(coordinator: Any, r_idx: int, expert_id: int, payload: Mapping[str, Any]) -> None:
    key = (int(r_idx), int(expert_id))
    fms = payload.get("fleet_muon_state")
    if fms is not None and hasattr(coordinator, "fleet_muon_state"):
        coordinator.fleet_muon_state[key] = fms
    fmm = payload.get("fold_muon_meta")
    if fmm is not None and hasattr(coordinator, "_fold_muon_meta"):
        coordinator._fold_muon_meta[key] = dict(fmm) if isinstance(fmm, Mapping) else fmm
    oom = payload.get("owner_outer_momentum")
    if oom is not None and hasattr(coordinator, "owner_outer_momentum"):
        coordinator.owner_outer_momentum[key] = oom


@torch.no_grad()
def apply_ownership_epoch_transition(
    coordinator: Any,
    controller: Any,
    *,
    old_assignment: BlockAssignment,
    new_epoch: VerifiedOwnershipEpoch,
    new_assignment: BlockAssignment,
    my_pid: str,
    my_inc: int,
    my_composer_id: int,
    bundle_fetcher: Callable[[int, int, bytes], bytes] | None = None,
    evl_sync_fn: Callable[[int], None] | None = None,
    evl_tail_fn: Callable[[int], Mapping[tuple[int, int], tuple[int, str]] | None] | None = None,
    refresh_synced: Callable[[int, int], None] | None = None,
    step: int = 0,
    is_historical_replay: bool = False,
) -> dict[str, Any]:
    """Atomically apply a verified validator-signed ownership epoch at an optimizer step boundary.

    Fail-closed:
      - Planned adoption verifies exact SHA-256 of the transferred ``BlockTransferBundle``
        against ``epoch.block_entry(b)['handoff_state_digest']`` before touching any master,
        restores transferred pending inbox evidence, and schedules term-advancing keyframes.
      - Failover adoption never accepts an all-zero digest; verifies resident EVL state matches
        either the exact signed snapshot digest or the relay's current EVL tail (at or beyond
        the snapshot, so a late old-term version never causes infinite deferral).
      - Adopter restart / skipped-epoch recovery (`retain` on a block we do not yet hold locally)
        reconstructs cold masters from verified resident EVL state instead of raising forever.
      - Demotion clears owner masters, momentum, and private ledgers before flipping routing.
    """
    geometry = new_assignment.geometry
    _require(old_assignment.geometry == geometry, D.REFUSED_BINDING, "geometry mismatch across epoch transition")
    # Fail closed BEFORE mutating coordinator/optimizer/controller state.
    new_assignment.validate_successor(old_assignment)

    old_blocks = set(old_assignment.blocks_for(my_pid, my_inc))
    new_blocks = set(new_assignment.blocks_for(my_pid, my_inc))
    added_blocks = sorted(new_blocks - old_blocks)
    removed_blocks = sorted(old_blocks - new_blocks)
    retained_blocks = sorted(old_blocks & new_blocks)

    # Drain any pending owner lane work before mutating owner rows or routing.
    if hasattr(coordinator, "optimizer") and hasattr(coordinator.optimizer, "drain_owner_lane"):
        coordinator.optimizer.drain_owner_lane()
    if hasattr(coordinator, "_fence_owner_masters"):
        coordinator._fence_owner_masters()

    # Clear pending owner folds on controller so set_owner_assignment never trips on stale folds.
    pending_folds = getattr(controller, "_pending_owner_folds", None)
    if isinstance(pending_folds, dict) and removed_blocks:
        for b in removed_blocks:
            for layer, expert in _block_slots(geometry, b):
                pending_folds.pop(ExpertStateKey(layer, expert), None)

    adopted_details: dict[int, str] = {}
    refreshed_keys: list[tuple[int, int]] = []
    failover_keys: list[ExpertStateKey] = []
    repair_keyframe_keys: list[ExpertStateKey] = []
    transferred_evidence_count = 0
    adopted_beyond_snapshot_blocks: list[int] = []

    def _cold_adopt_block(block: int, slots: tuple[tuple[int, int], ...], mode_label: str) -> None:
        adopted_pairs: list[tuple[int, int]] = []
        committed_masters: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        for layer, expert in slots:
            r_idx = _runtime_index_for_layer(coordinator, layer)
            rt = coordinator.runtimes[r_idx]
            cold = reconstruct_owner_masters(rt, expert)
            adopted_pairs.append((r_idx, expert))
            committed_masters[(r_idx, expert)] = cold
            ek = ExpertStateKey(layer, expert)
            failover_keys.append(ek)
            repair_keyframe_keys.append(ek)
        coordinator.prepare_owner_adoption(adopted_pairs, committed_masters=committed_masters)
        coordinator.commit_owner_adoption()
        for layer, expert in slots:
            r_idx = _runtime_index_for_layer(coordinator, layer)
            if hasattr(coordinator, "fleet_muon_state"):
                coordinator.fleet_muon_state.pop((r_idx, expert), None)
            if hasattr(coordinator, "_fold_muon_meta"):
                coordinator._fold_muon_meta.pop((r_idx, expert), None)
            refreshed_keys.append((r_idx, expert))
        adopted_details[block] = mode_label

    # 1. Stage and commit all newly added blocks FIRST (all-or-nothing per block).
    for block in added_blocks:
        entry = new_epoch.block_entry(block)
        mode = str(entry["handoff_mode"])
        expected_digest = bytes(entry["handoff_state_digest"])
        slots = _block_slots(geometry, block)

        if mode == "planned":
            _require(expected_digest != ZERO_STATE_DIGEST, D.REFUSED_DIGEST, f"planned block {block} has all-zero digest")
            if evl_sync_fn is not None:
                evl_sync_fn(block)
            raw_bundle: bytes | None = None
            if bundle_fetcher is not None:
                try:
                    raw_bundle = bundle_fetcher(block, new_epoch.epoch, expected_digest)
                except DynError as exc:
                    if is_historical_replay and exc.status == D.RETRY_UNAVAILABLE:
                        raw_bundle = None
                    else:
                        raise
            elif not is_historical_replay:
                raise DynError(D.RETRY_UNAVAILABLE, f"planned handoff for block {block} requires bundle_fetcher")

            if raw_bundle is None and is_historical_replay:
                # Historical replay after restart when the old planned bundle was already garbage-collected:
                # safely reconstruct cold masters from verified resident EVL state.
                _cold_adopt_block(block, slots, "planned_replay_cold")
                continue

            assert raw_bundle is not None
            bundle = verify_block_state_bundle(
                raw_bundle,
                expected_digest,
                geometry,
                block,
                run_id=new_epoch.run_id,
                epoch=new_epoch.epoch,
            )
            adopted_pairs = []
            committed_masters = {}
            pending_to_restore: list[bytes] = []
            beyond_slots: set[tuple[int, int]] = set()
            for layer, expert in slots:
                r_idx = _runtime_index_for_layer(coordinator, layer)
                rt = coordinator.runtimes[r_idx]
                sp = bundle["slots"][(layer, expert)]
                resident_v = int(rt.base_versions[expert])
                bundle_v = int(sp["bank"]["base_version"])
                if resident_v > bundle_v:
                    # A late old-term EVL version landed after the donor cut the
                    # planned handoff bundle. Never regress resident EVL state
                    # back to bundle_v and never wedge the adopter forever: keep
                    # the strictly newer resident EVL bank, cold-reconstruct fp32
                    # masters from it, and force a fresh keyframe at the new term.
                    beyond_slots.add((r_idx, expert))
                    committed_masters[(r_idx, expert)] = reconstruct_owner_masters(rt, expert)
                    failover_keys.append(ExpertStateKey(layer, expert))
                else:
                    if _install_published_bank_if_newer(rt, expert, sp["bank"]):
                        refreshed_keys.append((r_idx, expert))
                    committed_masters[(r_idx, expert)] = sp["fp32_masters"]
                adopted_pairs.append((r_idx, expert))
                pending_to_restore.extend(sp.get("pending_evidence") or ())
                repair_keyframe_keys.append(ExpertStateKey(layer, expert))
            if beyond_slots:
                adopted_beyond_snapshot_blocks.append(int(block))

            coordinator.prepare_owner_adoption(adopted_pairs, committed_masters=committed_masters)
            coordinator.commit_owner_adoption()
            for layer, expert in slots:
                r_idx = _runtime_index_for_layer(coordinator, layer)
                if (r_idx, expert) in beyond_slots:
                    if hasattr(coordinator, "fleet_muon_state"):
                        coordinator.fleet_muon_state.pop((r_idx, expert), None)
                    if hasattr(coordinator, "_fold_muon_meta"):
                        coordinator._fold_muon_meta.pop((r_idx, expert), None)
                else:
                    _restore_coord_slot_state(coordinator, r_idx, expert, bundle["slots"][(layer, expert)])
                refreshed_keys.append((r_idx, expert))
            inbox = getattr(controller, "evidence_inbox", None)
            if pending_to_restore and inbox is not None and hasattr(inbox, "import_key_evidence"):
                transferred_evidence_count += int(inbox.import_key_evidence(pending_to_restore))
            adopted_details[block] = "planned_beyond_snapshot" if beyond_slots else "planned"

        elif mode == "failover":
            _require(expected_digest != ZERO_STATE_DIGEST, D.REFUSED_DIGEST, f"failover block {block} has all-zero digest")
            if evl_sync_fn is not None:
                evl_sync_fn(block)
            actual_digest = resident_block_snapshot_digest(coordinator, geometry, block)
            if actual_digest != expected_digest:
                # Allow resident state strictly caught up to the relay's current EVL tail
                # (at or beyond the failover snapshot) so a late old-term version never
                # makes the adopter defer forever.
                caught_up = False
                if callable(evl_tail_fn):
                    relay_tail = evl_tail_fn(block)
                    if relay_tail is not None:
                        relay_digest = evl_block_snapshot_digest(relay_tail, geometry, block)
                        if relay_digest == actual_digest:
                            caught_up = True
                            adopted_beyond_snapshot_blocks.append(int(block))
                if not caught_up:
                    raise DynError(
                        D.REFUSED_DIGEST,
                        f"failover block {block} resident EVL digest {actual_digest.hex()[:12]} != expected {expected_digest.hex()[:12]}",
                    )
            _cold_adopt_block(block, slots, "failover")

        elif mode in ("genesis", "retain"):
            # `genesis`: initial epoch adoption; `retain`: adopter restarted or caught up
            # after missing an earlier epoch where it was assigned this block.
            if evl_sync_fn is not None:
                evl_sync_fn(block)
            _cold_adopt_block(block, slots, "restart_resume" if mode == "retain" else "genesis")
        else:
            raise DynError(D.REFUSED_STATE, f"unexpected handoff_mode {mode!r} for newly adopted block {block}")

    # 2. Demote removed blocks cleanly.
    if removed_blocks:
        released_pairs: list[tuple[int, int]] = []
        released_keys: list[ExpertStateKey] = []
        for block in removed_blocks:
            for layer, expert in _block_slots(geometry, block):
                r_idx = _runtime_index_for_layer(coordinator, layer)
                rt = coordinator.runtimes[r_idx]
                if expert in rt.owner_expert_ids:
                    released_pairs.append((r_idx, expert))
                released_keys.append(ExpertStateKey(layer, expert))
        if released_pairs:
            coordinator.demote_owner_block(released_pairs)
        if released_keys and hasattr(controller, "reset_promotion_key_state"):
            controller.reset_promotion_key_state(released_keys, watermark=int(step))

    # 3. Reset stale evidence/pending queues for cold-adopted keys, and release handoff quiesce.
    if failover_keys and hasattr(controller, "reset_promotion_key_state"):
        controller.reset_promotion_key_state(failover_keys, watermark=int(step))
    if hasattr(controller, "clear_quiesced_handoff_keys"):
        controller.clear_quiesced_handoff_keys()

    # 4. Atomically install the new BlockAssignment as process-wide routing truth.
    controller.set_owner_assignment(new_assignment)

    # 5. Refresh grouped execution buffers for every adopted/updated expert.
    if callable(refresh_synced):
        seen_refresh: set[tuple[int, int]] = set()
        for r_idx, expert in refreshed_keys:
            if (r_idx, expert) not in seen_refresh:
                refresh_synced(r_idx, expert)
                seen_refresh.add((r_idx, expert))

    # 6. Schedule an immediate repair/adoption keyframe at the new term for ALL adopted
    # blocks (planned, failover, and restart_resume) so the relay EVL log itself immediately
    # advances to (new_epoch, new_term) and refuses old-term frames.
    if repair_keyframe_keys and hasattr(controller, "schedule_repair_keyframe"):
        seen_ek: set[ExpertStateKey] = set()
        for ek in repair_keyframe_keys:
            if ek in seen_ek:
                continue
            seen_ek.add(ek)
            try:
                controller.schedule_repair_keyframe(ek)
            except Exception:
                pass

    return {
        "epoch": int(new_epoch.epoch),
        "effective_head_seq": int(new_epoch.effective_head_seq),
        "my_pid": str(my_pid),
        "my_inc": int(my_inc),
        "my_composer_id": int(my_composer_id),
        "adopted_blocks": added_blocks,
        "adopted_modes": adopted_details,
        "adopted_beyond_snapshot_blocks": adopted_beyond_snapshot_blocks,
        "transferred_evidence_count": int(transferred_evidence_count),
        "demoted_blocks": removed_blocks,
        "retained_blocks": retained_blocks,
        "active_blocks": sorted(new_blocks),
        "terms": {int(b["block"]): int(b["term"]) for b in new_epoch.blocks},
    }
