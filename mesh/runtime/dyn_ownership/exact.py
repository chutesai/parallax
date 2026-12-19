"""Original exact handoff structural validation without allocating device tensors.

Physical capture/install remains in handoff.py. Both hosts share these SAME
attempt, component, warm-state, head, lineage and intake checks.
"""
from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as formats, tensors as typed
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS, FailoverAttempt, HEAD_RECORD
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D
from .protocol import OPT_ROWS, require


def slot_payload(state, layer, expert):
    # The original canonical typed round trip still checks every tensor byte
    # and container. Structural validation only needs the returned key sets.
    return typed.unpack(typed.pack(formats.slot_values(state, layer, expert)))


class HandoffAttempt(FailoverAttempt):
    allowed_own_states = ('SEALED',)

    def __post_init__(self):
        super().__post_init__()
        require(self.xfer['kind'] == 'handoff' and 'manifest_cid' in self.xfer
                and self.own.get('retained_manifest_cid') == self.xfer['manifest_cid'],
                'exact adoption requires eligible sealed handoff manifest', D.REFUSED_RECEIPT)


def validate_exact_state(state, *, head_bytes, binding, run_object=None):
    """Exact profile completeness, including byte-identical committed head pin."""
    cpu_profile = False
    if run_object is not None:
        run = S.RUN_OBJECTS.validate(run_object)
        require(S.binding_of(run) == S.binding_of(binding) and state.geometry.record_version == run['v'],
                'exact state run/geometry version differs', D.REFUSED_BINDING)
        if run.get('state_paging',{}).get('v') in (1,2,3):
            from mesh.runtime.fleet_cpu_state import validate
            validate(state, run)
            cpu_profile = True
        elif run.get('state_paging',{}).get('v') == 4:
            from mesh.runtime.fleet_native_pages import (
                _cbor_uint_header, block_geometry as native_block_geometry, policy as native_policy,
            )
            p = native_policy(run)
            total_bytes = (
                1 + len(cbor.encode('block')) + len(cbor.encode(state.block))
                + len(cbor.encode('components')) + len(_cbor_uint_header(4, len(state.components)))
                + sum(len(_cbor_uint_header(2, len(c))) + len(c) for c in state.components)
            )
            require(
                state.geometry == native_block_geometry(run)
                and len(state.components) == 12
                and all(state.components)
                and 0 < total_bytes <= p['max_state_bytes'],
                'native exact state representation differs', D.REFUSED_DIGEST,
            )
    slots = {(l, e) for b, l, e in state.geometry.slots if b == state.block}
    for name in BLOCK_COMPONENTS:
        expected = {(None, None)} if name in ('consumed_sequences', 'evidence_watermarks') else set(slots)
        if name in ('router_balancing', 'publication_lineage'):
            expected.add((None, None))
        require({(l, e) for l, e, _ in state._iter_row_views(state.component(name))} == expected,
                f'incomplete exact component: {name}')
    read_slot = None if cpu_profile else formats.block_slot_reader(state)
    sorted_slots = sorted(slots) if read_slot is not None else ()
    if sorted_slots:
        import time as _time
        last_log = _time.monotonic()
        total_slots = len(sorted_slots)
        for idx, (layer, expert) in enumerate(sorted_slots, 1):
            payload = read_slot(layer, expert)
            moments = payload['optimizer_moments']
            require(set(moments) == {'owner', 'full', 'rewarm', 'config', 'live'}, 'incomplete exact optimizer state')
            require(set(payload['optimizer_steps']) == set(OPT_ROWS), 'incomplete exact step bookkeeping')
            now = _time.monotonic()
            if (now - last_log) >= 15.0:
                last_log = now
                print(
                    f"NATIVE_VALIDATE_EXACT_STATE block={state.block} done={idx}/{total_slots}",
                    flush=True,
                )
    lineage = next((bytes(data) for l, e, data in state._iter_row_views(state.component('publication_lineage')) if l is None), None)
    head = HEAD_RECORD.decode(head_bytes)
    require(head['block'] == state.block, 'exact head names another block', D.REFUSED_BINDING)
    require(lineage == cbor.encode(dict(**binding, block=state.block, head_digest=ids.sha256(head_bytes),
                                        term=head['term'], fold_seq=head['fold_seq'])),
            'exact state publication lineage differs from committed head bytes', D.REFUSED_DIGEST)
    state.check_consumed_vector(head['consumed_vector_cid'])
    return state
