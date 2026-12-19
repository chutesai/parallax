"""Accepted MLX owner checkpoint reader; no state or authority defaults."""
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.fleet_native_export import NativeTensorReader
from mesh.runtime.fleet_native_handoff import geometry
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def owner_export(artifacts, block):
    """Decode the SAME original owner profile used by the relay E consumer.

    RankNativeArtifacts already checks the accepted source and every payload
    CID. The original state digest remains independent of device readbacks.
    """
    descriptor = artifacts.value['descriptor']
    require(descriptor.get('kind') == 'mlx-main-v2' and ids.is_cid(descriptor.get('owner_state')),
            D.RETRY_UNAVAILABLE, 'accepted full MLX original owner checkpoint required')
    row = artifacts.read_value(descriptor['owner_state'])
    require(type(row) is dict and set(row) == {'v', 'kind', 'block', 'state_digest', 'slots', 'globals'} and
        type(row['v']) is int and row['v'] == 1 and row['kind'] == 'native-original-owner-v1' and
        type(row['block']) is int and row['block'] == block, D.REFUSED_BINDING)
    g = geometry(artifacts.run)
    require(type(row['slots']) is dict and set(row['slots']) == {(l, e) for b, l, e in g.slots if b == block},
            D.REFUSED_BINDING)
    globals_ = row['globals']
    require(type(globals_) is dict and set(globals_) == {'router_balancing', 'publication_lineage',
        'consumed_sequences', 'evidence_watermarks'} and all(type(v) is bytes for v in globals_.values()),
        D.REFUSED_BINDING)
    reader = NativeTensorReader(artifacts)
    values = None
    if callable(getattr(artifacts, 'read_many', None)):
        from mesh.runtime.fleet_native_source_groups import tensor_values
        # Shared small leaves from all assigned slots may fit one bounded
        # read. Otherwise retain the original per-slot authenticated groups.
        values = tensor_values(reader, row['slots'], require_all_small=True)
    slots = {key:reader.tree(slot, values=values) for key, slot in row['slots'].items()}
    state = A.create_block(geometry=g, block=block, slots=slots,
        router_balancing=V.unpack(globals_['router_balancing']),
        publication_lineage=globals_['publication_lineage'], consumed_vector=globals_['consumed_sequences'],
        bookkeeping_vector=globals_['evidence_watermarks'], state_type=BlockInstallState)
    require(state.state_digest == row['state_digest'], D.REFUSED_DIGEST)
    return state


def attach_learner(*, inputs, stream, export, original, rates, bookkeeping, require_mounts,
                   accepted_class, bootstrap, open_admission_record=None):
    """Construct the packaged resident and bind its signed owner share (or non-owner learner bookkeeping)."""
    from mesh.participant.backends.mlx import attach
    from mesh.runtime.fleet_native_bookkeeping import MLXLearnerBookkeeping, MLXPhysicalBookkeeping
    from mesh.runtime.fleet_native_quantizer import initialize_mlx
    initialize_mlx(export.recipe['sync'])
    attached = attach(inputs=inputs, provider=stream, export=export, documents=stream.documents,
        rates=rates, bookkeeping=bookkeeping, watchdog_ns=inputs.run_object['timing']['T_rank']*1_000_000,
        require_mounts=require_mounts, accepted_class=accepted_class, bootstrap=bootstrap)
    try:
        if original is not None:
            attached.mount_owner_state(run=inputs.run_object, original=original)
            if isinstance(bookkeeping, MLXPhysicalBookkeeping):
                bookkeeping.bind(attached._session, stream, session_source=lambda:attached._session)
        else:
            from mesh.control import open_admission as OA, schema as S
            is_reserved = S.is_native_reserved(
                inputs.run_object, inputs.participant_id, inputs.incarnation, capacity_class=accepted_class
            )
            is_open_admitted = (
                OA.is_enabled(inputs.run_object)
                and type(open_admission_record) is dict
                and open_admission_record.get('participant_id') == inputs.participant_id
                and open_admission_record.get('capacity_class') == accepted_class
                and open_admission_record.get('binding') == S.binding_of(inputs.run_object)
                and open_admission_record['incarnation_min'] <= int(inputs.incarnation) <= open_admission_record['incarnation_max']
            )
            require(
                (is_reserved or is_open_admitted)
                and S.trunk_authority_of(inputs.run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME,
                D.REFUSED_CAPACITY,
                'non-owner MLX attach requires a signed reserved or validator-admitted participant under legacy_home',
            )
            session = attached._ensure_session()
            if isinstance(bookkeeping, MLXLearnerBookkeeping):
                bookkeeping.bind(session, stream, session_source=lambda: attached._session)
        return attached
    except BaseException:
        attached.discard()
        raise
