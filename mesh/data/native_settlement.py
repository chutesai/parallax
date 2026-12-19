"""Native cleanup under the original G fence and revoke-receipt algorithm.

An expired qualification must never resurrect authority or prevent cleanup of
an irreversibly fenced tail. The signed original run/subject remains required;
every original source, deleted-auth, floor, ack and receipt check still runs.
"""
from mesh.control import schema as S
from mesh.control.services.native_execution import NativeGrantExecution
from mesh.data.cpu_settlement import keys as keys, conjoin_sources
from mesh.runtime.fleet_native_objects import checked
from mesh.runtime.fleet_native_registry import inventory
from mesh.runtime.join_control_pack import require
from mesh.wire.status import DynStatus as D


def _admission_reader_with_mark(authority, run):
    """Admission log reader that carries the relay's persisted log mark (rollback refusal after a restart)."""
    from mesh.control import open_admission as OA
    _rt_ns = getattr(getattr(getattr(authority, 'reads', None), 'keeper', None), 'runtime', None)
    _hwm_ns = getattr(_rt_ns, 'open_admission_hwm_path', None) or getattr(authority, 'open_admission_hwm_path', None)
    _head_ns = getattr(_rt_ns, 'signed_head_open_admit_log_head', None)
    if not callable(_head_ns):
        _head_ns = None
    return OA.OpenAdmissionStoreReader(
        authority.store, run, hwm_path=_hwm_ns, head_log_head_provider=_head_ns,
    )


def conjoin(authority, tx, reads, pid, inc, rid, fence):
    execution = authority.native_execution
    require(type(execution) is NativeGrantExecution and
        execution.raw == S.RUN_OBJECTS.encode(authority.ro) and
        2 in authority.supported_run_versions, D.REFUSED_POLICY)
    fetch = execution.reads.fetch
    if fetch is None:
        fetch = execution.reads.keeper.store.get
    policy = execution.owner_policy.check(authority.ro, reads.get('policy'), fetch)
    require(policy['v'] == 2 and policy['execution_profile'] == 'production' and
        'cpu_execution' not in policy, D.REFUSED_POLICY)
    run = authority.ro
    if 'native_exports_cid' in run:
        inv = inventory(checked(fetch, run['native_exports_cid']), run)
        exports = inv['exports']
        legacy_rejoin = S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME and inc > 1
        in_exports = any(
            e['participant_id'] == pid
            and (e['incarnation'] == inc or (legacy_rejoin and e['incarnation'] == 1))
            for e in exports
        )
        if not in_exports:
            from mesh.control import open_admission as OA
            admitted_for_settle = False
            if OA.is_enabled(run) and inv.get('class_templates'):
                reader = _admission_reader_with_mark(authority, run)
                reader.verify_log_integrity()
                admit_row, _ = reader._get(reader.admit_suffix(pid))
                if admit_row is not None:
                    rec = OA.verify_admission_record(
                        admit_row.value,
                        run_object=run,
                        participant_id=pid,
                        incarnation=inc,
                        check_expiry=False,
                    )
                    admitted_for_settle = any(
                        t['capacity_class'] == rec['capacity_class']
                        for t in (inv.get('class_templates') or ())
                    )
            require(admitted_for_settle, D.REFUSED_AUTH)
    else:
        # Zero-learner open-admission legacy_home runs have no pre-sealed native_exports_cid;
        # verify the participant's validator-quorum-signed AdmissionRecord directly (fail-closed).
        from mesh.control import open_admission as OA
        require(OA.is_enabled(run), D.REFUSED_AUTH)
        reader = _admission_reader_with_mark(authority, run)
        reader.verify_log_integrity()
        admit_row, _ = reader._get(reader.admit_suffix(pid))
        require(admit_row is not None, D.REFUSED_AUTH)
        rec = OA.verify_admission_record(
            admit_row.value,
            run_object=run,
            participant_id=pid,
            incarnation=inc,
            check_expiry=False,
        )
        allowed_classes = set(run.get('allowed_capacity_classes') or ())
        require(rec['capacity_class'] in allowed_classes, D.REFUSED_AUTH)
    conjoin_sources(authority, tx, reads, pid, inc, rid, fence)
