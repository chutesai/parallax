"""Deterministic node-local transfers at an owner fold safe point (§3.4)."""

from mesh.runtime.promotion_adoption import FailoverNodeAbort
from mesh.wire import ids

from .handoff import collective_rows, slot_payload, install_exact_slice, runtime_index
from .state import export_slot, pack, require


def remap_owner_blocks(lockstep, coordinator, *, geometry, old_slices, new_blocks, states,
                       run_object, bridge=None, install_router, read_router):
    """Transfer retained warm rows, verify every destination, then drop old rows.

    old_slices is the installed local layout broadcast at the safe point. states
    are verified rank-independent block states for this cut. The ratified global
    ordinal rule leaves retained ranks unchanged for ordinary held-list changes;
    this sequence also handles an actual changed installed row location. It
    never changes sealed geometry or invents another slicing rule.
    """
    try:
        rank_count = run_object['rank_count']
        require(len(old_slices) == rank_count == lockstep.world_size, 'remap rank vector differs from seal')
        old_flat = [slot for rank in old_slices for slot in rank]
        require(len(old_flat) == len(set(old_flat)), 'remap old layout duplicates a slot')
        new_slices = geometry.rank_slices(new_blocks, rank_count)
        new_flat = {slot for rank in new_slices for slot in rank}
        require(set(states) == set(new_blocks), 'remap requires every destination block state')
        retained = sorted(new_flat & set(old_flat))

        def export(slot):
            if slot not in old_slices[lockstep.rank]:
                return None
            _, layer, expert = slot
            return export_slot(coordinator, runtime_index(coordinator, layer), expert, bridge=bridge)

        gathered = collective_rows(lockstep, slots=retained, export=export, run_object=run_object)
        for block, layer, expert in retained:
            require(pack(gathered[(block, layer, expert)]) == pack(slot_payload(states[block], layer, expert)),
                    'retained owner state differs from expected manifest')
        local_slots = new_slices[lockstep.rank]
        # Verify before the first mutation on ANY rank, including wrong N or a
        # corrupted retained row. No rank can proceed alone after a refusal.
        facts = lockstep.gather_cbor(dict(rank=lockstep.rank, digest=ids.sha256(pack([
            (block, states[block].state_digest) for block in sorted(states)]))), max_bytes=run_object['limits']['max_value_bytes'])
        require(len(facts) == rank_count and all(f['rank'] == i and f['digest'] == facts[0]['digest']
                                                for i, f in enumerate(facts)), 'remap state snapshot diverged')
        ok = True
        try:
            for block in sorted(new_blocks):
                slots = tuple(s for s in local_slots if s[0] == block)
                install_exact_slice(coordinator, states[block], slots, bridge=bridge,
                                    install_router=install_router, read_router=read_router)
        except Exception:
            ok = False
        if not lockstep.sync(ok):
            raise FailoverNodeAbort('remap install/readback failed; whole node abort required')
        # No rank releases its old rows until every destination has read back
        # successfully on every rank. A failed release is itself node-fatal.
        ok = True
        try:
            released = [(runtime_index(coordinator, layer), expert)
                        for block, layer, expert in old_slices[lockstep.rank]
                        if (block, layer, expert) not in local_slots]
            if released:
                coordinator.demote_owner_block(released)
        except Exception:
            ok = False
        if not lockstep.sync(ok):
            raise FailoverNodeAbort('remap release failed; whole node abort required')
        return new_slices
    except Exception as exc:
        coordinator._ownership_tainted = True
        if isinstance(exc, FailoverNodeAbort):
            raise
        raise FailoverNodeAbort('remap failed; whole node abort required') from exc
