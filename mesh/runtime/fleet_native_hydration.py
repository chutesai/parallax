"""A released learner acknowledges its cold E, F and both canonical FAA inputs on one rank generation."""
import time

from mesh.control.native_faa_seed import NAMES
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeHydrate'


def selected(run):
    from mesh.runtime.fleet_native_opening_numerical import enabled
    return (enabled(run) and 'native_learner_roster' in run and
            run.get('native_faa_seed', {}).get('v') == 2 and run.get('native_trunk_model', {}).get('v') in (3, 4, 5))


def legacy_home_selected(run):
    from mesh.control import schema as S
    return (
        S.trunk_authority_of(run) == S.TRUNK_AUTHORITY_LEGACY_HOME
        and S.is_native_owner_layout(run)
    )


def rank_digest(report):
    return ids.sha256(cbor.encode(report))


def hydrate_legacy_home(bootstrap, backend, records, *, local_resumed=False, reserved=False):
    from mesh.wire.status import DynError
    run = bootstrap.inputs.run_object
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    require(legacy_home_selected(run) and bootstrap._active, D.REFUSED_POLICY)
    health, progress = backend.health(), backend.progress()
    block = int(bootstrap.snapshot['block'])
    cold_rejoin = (not local_resumed) and int(bootstrap.inputs.incarnation) > 1
    report = dict(
        mode='legacy_home',
        source=bootstrap.source,
        block=block,
        steps=int(health['optimizer_steps']),
        tokens=int(progress.tokens),
        local_resumed=bool(local_resumed),
        records={} if (local_resumed or cold_rejoin or reserved) else dict(records),
    )
    if reserved:
        report['reserved'] = True
    expected_digest = rank_digest(report)
    reply = None
    for attempt in range(10):
        try:
            reply = bootstrap.request(OPERATION, report)
            break
        except DynError as exc:
            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                raise
            budget.check()
            bootstrap.fleet.client.endpoint.cancel.wait(0.25)
    require(
        type(reply) is dict
        and ids.is_cid(reply.get('source_head_cid'))
        and reply.get('rank_digest') == expected_digest,
        D.REFUSED_DIGEST,
    )
    budget.check()
    print(
        f'NativeHydrate legacy_home complete block={block} local_resumed={bool(local_resumed)} reserved={bool(reserved)} steps={int(health["optimizer_steps"])}',
        flush=True,
    )


def hydrate(bootstrap, backend, fragments, records):
    from mesh.runtime.fleet_native_opening_numerical import verify_checkpoint
    run = bootstrap.inputs.run_object
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    require(selected(run) and bootstrap._active, D.REFUSED_POLICY)
    current = bootstrap.check()
    require(current['run_status'] == 'TRAINING', D.REFUSED_STATE)
    # Bootstrap owns the new backend exclusively until attach returns. Recapture
    # the actual paged owner and entire numerical resident after both FAA reads.
    state = backend.capture_block(current['block'], head_bytes=current['head'])
    observed = verify_checkpoint(bootstrap, backend)
    require(bootstrap.check()['source_head_cid'] == current['source_head_cid'], D.HEAD_BELOW_FLOOR)
    report = dict(source=bootstrap.source, source_head_cid=current['source_head_cid'],
                  block=current['block'], head_digest=ids.sha256(current['head']), state_digest=state.state_digest,
                  observation=observed, fragments=list(fragments), records=records)
    reply = bootstrap.request(OPERATION, report)
    require(reply == dict(source_head_cid=current['source_head_cid'], rank_digest=rank_digest(report)), D.REFUSED_DIGEST)
    budget.check()


def supervisor_hydrate(fleet, body, *, deadline, cancel):
    from mesh.control.native_learner_roster import admit
    from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
    from mesh.runtime.fleet_native_faa_basis import accepted
    from mesh.runtime.fleet_native_opening import observe_ready
    from mesh.runtime.fleet_native_opening_numerical import checkpoint_source
    from mesh.runtime.native_trunk_model import MAX_FRAGMENTS, _index

    learner = fleet.learner
    run = learner.run_object
    if type(body) is dict and body.get('mode') == 'legacy_home':
        from mesh.control import schema as S
        require(legacy_home_selected(run), D.REFUSED_POLICY)
        deadline = min(deadline, time.monotonic() + run['timing']['T_coll'] / 1000)
        budget = ReadBudget(deadline, cancel)
        budget.check()
        require(cancel is not None and fleet.journal.same_boot, D.UNKNOWN_COMMIT)
        is_reserved = body.get('reserved') is True
        expected_keys = {'mode', 'source', 'block', 'steps', 'tokens', 'local_resumed', 'records'}
        if is_reserved:
            expected_keys.add('reserved')
        require(
            set(body) == expected_keys
            and ids.is_cid(body['source'])
            and type(body['block']) is int
            and (body['block'] == -1 if is_reserved else 0 <= body['block'] < 128)
            and type(body['steps']) is int and body['steps'] >= 0
            and type(body['tokens']) is int and body['tokens'] >= 0
            and type(body['local_resumed']) is bool
            and type(body['records']) is dict,
            D.REFUSED_BINDING,
        )
        local_resumed = bool(body['local_resumed'])
        cold_rejoin = (not local_resumed) and int(learner.inc) > 1
        if is_reserved:
            from mesh.control import open_admission as OA
            is_genesis_reserved = S.is_native_reserved(run, learner.pid, learner.inc)
            if not is_genesis_reserved:
                require(
                    OA.is_enabled(run),
                    D.REFUSED_CAPACITY,
                    'non-owner hydration requires a signed reserved participant or valid open-admission record',
                )
                oa_reader = getattr(getattr(fleet, 'reads', None), 'open_admission_reader', None)
                require(
                    oa_reader is not None,
                    D.REFUSED_AUTH,
                    'non-owner hydration requires an open-admission record reader',
                )
                learner_pub = getattr(getattr(learner, 'identity', None), 'public_key', None)
                oa_reader.verify_participant(
                    learner.pid,
                    learner.inc,
                    node_pubkey=learner_pub,
                )
            if local_resumed:
                require(learner.inc > 1 and body['steps'] > 0 and body['tokens'] > 0 and body['records'] == {},
                        D.REFUSED_PREDECESSOR)
            else:
                require(body['steps'] == 0 and body['tokens'] == 0 and body['records'] == {},
                        D.REFUSED_BINDING)
        elif local_resumed:
            require(learner.inc > 1 and body['steps'] > 0 and body['tokens'] > 0 and body['records'] == {},
                    D.REFUSED_PREDECESSOR)
        elif cold_rejoin:
            require(
                body['steps'] == 0 and body['tokens'] == 0 and body['records'] == {},
                D.REFUSED_BINDING,
            )
        else:
            require(
                body['steps'] == 0 and body['tokens'] == 0
                and set(body['records']) == set(NAMES)
                and all(ids.is_cid(cid) for cid in body['records'].values()),
                D.REFUSED_BINDING,
            )
        learner.gate.learner_hydrated = False
        learner.gate.hydration_channel = cancel
        measured = rank_digest(body)

        def install_legacy(rank, payload):
            require(
                rank == 0 and payload['run_object'] == run
                and payload['run_object_cid'] == learner.run_object_cid,
                D.HEAD_BELOW_FLOOR,
            )
            budget.check()
            cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
            require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
            release = fleet._opening_snapshot(deadline=cut.budget.deadline, cancel=cancel, cut=cut)
            from mesh.control import open_admission as _OA_hyd
            require(
                release['run_status'] == 'TRAINING' and (release['proof'] or _OA_hyd.allow_zero_learners(run)),
                D.REFUSED_RECEIPT,
            )
            if is_reserved:
                from mesh.control import learner_tier as _LT
                from mesh.runtime.fleet_native_window import _supervisor_class_tier_learner, reader_for
                src_cid, _, _ = SupervisorNativeArtifacts(fleet)._source(cut)
                require(src_cid == body['source'], D.REFUSED_BINDING)
                if _LT.is_enabled(run) and getattr(learner, '_learner_proof_provider', None) is not None:
                    _supervisor_class_tier_learner(fleet, cut, 'NativeClass', {}, budget=budget)
                else:
                    admit_rec_hyd = None
                    if not S.is_native_reserved(run, learner.pid, learner.inc):
                        cut_oa = getattr(cut, '_open_admission_reader', None) or getattr(
                            getattr(fleet, 'reads', None), 'open_admission_reader', None
                        )
                        require(cut_oa is not None, D.REFUSED_AUTH, 'open-admission reader missing on hydration cut')
                        learner_pub = getattr(getattr(learner, 'identity', None), 'public_key', None)
                        admit_rec_hyd, _ = cut_oa.verify_participant(learner.pid, learner.inc, node_pubkey=learner_pub)
                    if _OA_hyd.is_enabled(run) and _OA_hyd.light_heads_enabled(run):
                        require(admit_rec_hyd is not None, D.REFUSED_AUTH, 'open-admission record required')
                        table = S.validate_capability_limits(cut.blob(run['capability_limits']), run)
                        require(str(admit_rec_hyd['capacity_class']) in table['classes'], D.REFUSED_ROLE)
                    else:
                        reader = reader_for(fleet, cut)
                        reader.assess(reader.subject.capacity_class)
            elif not local_resumed and not cold_rejoin:
                accepted(cut, body['records'])
                with budget.locked(fleet.journal.lock):
                    rb = fleet.native_owner_readback
                    require(
                        rb is not None and rb[0] is cancel and rb[1] == body['block']
                        and fleet.native_faa_receiver is not None
                        and fleet.native_faa_receiver.cold_records_for(cancel) == body['records'],
                        D.REFUSED_RECEIPT,
                    )
            cut._participant_fences()
            cut._check_current()
            budget.check()
            return measured, payload['head_cid']

        def scoped_legacy(rank, payload):
            with learner._wire.scope(deadline=deadline, cancel=cancel):
                return install_legacy(rank, payload)

        def confirm_legacy(proof):
            require(
                proof.run_object_cid == learner.run_object_cid
                and proof.rank_digests == (measured,)
                and learner.gate.hydration_channel is cancel,
                D.REFUSED_DIGEST,
            )
            final = fleet.reads.cut(deadline=deadline, cancel=cancel)
            require(final.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
            final._participant_fences()
            final._check_current()
            budget.check()

        proof = learner.hydrate_learner(
            scoped_legacy, deadline=deadline, cancel=cancel, confirm_install=confirm_legacy,
        )
        # Opening FAA caches are never needed after hydration; release them and trim heap.
        for _attr in ('_verified_faa_states', '_verified_faa_pages'):
            _c = getattr(fleet, _attr, None)
            if isinstance(_c, dict):
                _c.clear()
        try:
            from mesh.runtime.host_memory_reclaim import trim_process_heap
            trim_process_heap()
        except Exception:
            pass
        if run.get('data_source') == 'canon_server' or run.get('canon_corpus') is not None:
            from mesh.wire.status import DynError as _DynError
            while (learner.gate.view or {}).get('run_status') != 'TRAINING':
                budget.check()
                poller = getattr(getattr(learner, 'session', None), 'poller', None)
                if callable(getattr(poller, 'request_refresh', None)):
                    poller.request_refresh()
                if cancel.wait(0.1):
                    raise _DynError(D.RETRY_UNAVAILABLE, 'hydration cancelled waiting for TRAINING head')
                try:
                    with learner._wire.scope(deadline=deadline, cancel=cancel):
                        learner._check()
                except _DynError as exc:
                    if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE):
                        raise
        return dict(source_head_cid=proof.head_cid, rank_digest=measured)
    require(selected(run) and fleet.native_faa_receiver is not None and fleet.native_trunk_receiver is not None,
            D.REFUSED_POLICY)
    admit(run, learner.pid, learner.inc)
    deadline = min(deadline, time.monotonic() + run['timing']['T_coll'] / 1000)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(cancel is not None and fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    require(type(body) is dict and set(body) == {'source', 'source_head_cid', 'block', 'head_digest',
            'state_digest', 'observation', 'fragments', 'records'} and ids.is_cid(body['source'])
            and ids.is_cid(body['source_head_cid']) and type(body['block']) is int and 0 <= body['block'] < 128
            and all(type(body[k]) is bytes and len(body[k]) == 32 for k in ('head_digest', 'state_digest'))
            and type(body['fragments']) is list and 0 < len(body['fragments']) <= MAX_FRAGMENTS
            and all(ids.is_cid(cid) for cid in body['fragments']) and type(body['records']) is dict
            and set(body['records']) == set(NAMES) and all(ids.is_cid(cid) for cid in body['records'].values()),
            D.REFUSED_BINDING)
    from mesh.runtime.fleet_native_numerical import validate
    validate(body['observation'])
    # The bridge serializes admission with its control requests. A cancelled
    # generation also closes the join gate if a reply is lost after hydration.
    learner.gate.learner_hydrated = False
    learner.gate.hydration_channel = cancel
    source_head = body['source_head_cid']
    measured = rank_digest(body)
    def install_rank(rank, payload):
        require(rank == 0 and payload['run_object'] == run and payload['run_object_cid'] == learner.run_object_cid
                and payload['head_cid'] == source_head, D.HEAD_BELOW_FLOOR)
        budget.check()
        cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
        require(cut.head_cid == source_head, D.HEAD_BELOW_FLOOR)
        cid, _, source = SupervisorNativeArtifacts(fleet)._source(cut)
        original = checkpoint_source(cut, cid, source, dict(v=7, source=body['source'],
            source_head_cid=source_head, head_digest=body['head_digest']))
        require(original['observation'] == body['observation'], D.REFUSED_DIGEST)
        ready = observe_ready(fleet, dict(block=body['block']), deadline=deadline, cancel=cancel)
        require(ready.get('ready') and ready['source_head_cid'] == source_head
                and ready['state_digest'] == body['state_digest'], D.REFUSED_RECEIPT)
        release = fleet._opening_snapshot(deadline=cut.budget.deadline, cancel=cancel, cut=cut)
        require(release['run_status'] == 'TRAINING' and release['proof'], D.REFUSED_RECEIPT)
        cut._check_current()
        accepted(cut, body['records'])
        _, index = _index(run, cut.blob)
        require(body['fragments'] == index['fragments'], D.REFUSED_DIGEST)
        with budget.locked(fleet.journal.lock):
            require(fleet.native_owner_readback == (cancel, body['block'], body['head_digest'], body['state_digest'])
                    and fleet.native_trunk_receiver.installed_for(cancel, cid, source_head, index['fragments'])
                    and fleet.native_faa_receiver.cold_records_for(cancel) == body['records'], D.REFUSED_RECEIPT)
            cut._participant_fences()
            cut._check_current()
            budget.check()
        return measured, source_head

    # The bounded install worker inherits the original wire allocation.
    def scoped_install(rank, payload):
        with learner._wire.scope(deadline=deadline, cancel=cancel):
            return install_rank(rank, payload)

    def confirm(proof):
        require(proof.head_cid == source_head and proof.run_object_cid == learner.run_object_cid
                and proof.rank_digests == (measured,), D.REFUSED_DIGEST)
        final = fleet.reads.cut(deadline=deadline, cancel=cancel)
        require(final.head_cid == source_head and learner.gate.hydration_channel is cancel, D.HEAD_BELOW_FLOOR)
        final._participant_fences()
        final._check_current()
        budget.check()

    learner.hydrate_learner(scoped_install, deadline=deadline, cancel=cancel, confirm_install=confirm)
    return dict(source_head_cid=source_head, rank_digest=measured)
