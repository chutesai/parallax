"""Actual full CPU E/F/FAA readback into the original learner admission gate."""
from mesh.control import schema as S
from mesh.runtime import fleet_cpu_state as C,fleet_state_pages as P
from mesh.runtime.join_control_pack import require
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D


def physical_digest(state,run,faa):
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    # The separately signed CPU lifecycle aliases the initialized complete
    # embedding to F. F retains its original pre-E publication lineage; only
    # that protocol pin is normalized, with every numerical/warm byte intact.
    trunk=CpuOwnerState._pin(state,run,None).to_bytes()
    return ids.sha256(cbor.encode(dict(v=1,run=S.RUN_OBJECTS.encode(run),rank=0,
        expert=state.state_digest,trunk=ids.sha256(trunk),
        faa=[dict(name=name,digest=ids.sha256(faa[name])) for name in ('indexer','router')])))


def supervisor_hydrate(fleet,body,*,deadline,cancel):
    from mesh.runtime import cpu_lifecycle as L
    from mesh.runtime.cpu_trunk_seed import snapshots
    from mesh.control.services.genesis_producers import GenesisProducers
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    from mesh.runtime.fleet_formats.adapters import load_block
    from mesh.runtime.promotion_adoption import BlockInstallState
    from mesh.runtime.committed_reads import ReadBudget
    L.work_policy(fleet.learner.run_object)
    fleet.learner.gate.learner_hydrated=False
    require(type(body) is dict and set(body) == {'model','faa','rank_digest'}
        and type(body['faa']) is dict and set(body['faa']) == {'indexer','router'}
        and all(type(raw) is bytes for raw in body['faa'].values()),D.REFUSED_BINDING)
    budget=ReadBudget(deadline,cancel)
    budget.check()
    require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    run=fleet.learner.run_object
    state_raw=fleet.assemble_state_pages(body['model'],block=0,budget=budget)
    state=load_block(state_raw,geometry=C.geometry(run),block=0,
        expected_digest=ids.sha256(state_raw),state_type=BlockInstallState)
    values,_=C.validate(state,run)
    require(all(v['optimizer_steps']['steps'] == 0 for v in values.values()),D.REFUSED_STATE)
    require(body['rank_digest'] == physical_digest(state,run,body['faa']),D.REFUSED_DIGEST)
    sources=GenesisProducers(fleet.reads,trunk_readiness=snapshots)
    original=[]
    def checked(cut):
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run)
            and cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_POLICY)
        own,head=cut.ownership(0).value,cut.head(0)
        require((own['state'],own['term'],head.value['term'],head.value['fold_seq']) == ('ACTIVE',1,1,1),D.REFUSED_TERM)
        sources.validate_installed_state(cut,state)
        proof=sources.readiness_proof(cut)
        require(proof is not None,D.REFUSED_RECEIPT)
        sources.validate_readiness(cut,proof)
        trunk=snapshots(cut)
        require(len(trunk) == 1 and trunk[0][:2] == (0,'0')
            and CpuOwnerState._pin(state,run,None).to_bytes() == trunk[0][2].raw,D.REFUSED_DIGEST,
            'complete physical CPU F differs from its independently committed parent')
        records=[]
        for name in ('indexer','router'):
            row=cut.record('services','faa/'+name,S.FAA_RECORD_V2)
            require(row.value['version'] == 0 and cut.blob(row.value['state_cid']) == body['faa'][name],
                D.REFUSED_DIGEST,'complete physical FAA differs from its original canonical version')
            records.append(row.raw)
        cut._participant_fences();cut._check_current();budget.check()
        return head.raw,cut.record('placement','trunk-parent/0',S.TRUNK_PARENT_V2).raw,*records
    def install_rank(rank,payload):
        budget.check()
        require(rank == 0 and payload['run_object'] == run
            and payload['run_object_cid'] == fleet.learner.run_object_cid,D.REFUSED_BINDING)
        cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
        require(cut.head_cid == payload['head_cid'],D.HEAD_BELOW_FLOOR)
        current=checked(cut)
        original.append(current)
        # This is the actual generation-MAC acknowledgement of the received
        # twice-read complete state, independently compared above. The rank
        # still holds its model lock across this original hydration call.
        return body['rank_digest'],cut.head_cid
    try:
        proof=fleet.learner.hydrate_learner(install_rank)
        current=fleet.reads.cut(deadline=deadline,cancel=cancel)
        require(len(original) == 1 and checked(current) == original[0],D.HEAD_BELOW_FLOOR,
            'a physical E/F/FAA source changed during learner hydration')
        require(proof.rank_digests == (body['rank_digest'],),D.REFUSED_DIGEST)
        budget.check()
        report=dict(source_head_cid=proof.head_cid,current_head_cid=current.head_cid,
            run_object_cid=proof.run_object_cid,rank_digests=list(proof.rank_digests),
            state_digest=state.state_digest)
        db = fleet.journal.db
        with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
                db, deadline, cancel) as execute:
            execute('BEGIN IMMEDIATE')
            try:
                current._participant_fences()
                current._check_current()
                execute('CREATE TABLE IF NOT EXISTS trainer_cpu_hydration '
                        '(physical BLOB PRIMARY KEY, report BLOB NOT NULL)')
                execute('INSERT OR REPLACE INTO trainer_cpu_hydration VALUES (?,?)',
                        (body['rank_digest'], cbor.encode(report)))
                budget.check()
                current._participant_fences()
                current._check_current()
                fleet.state_pages.release_in_transaction(execute, body['model'], 'hydration')
                current._participant_fences()
                current._check_current()
                execute('COMMIT')
            finally:
                if db.in_transaction:
                    db.execute('ROLLBACK')
        # Commit may finish after adoption or cancellation. The historical
        # report and released pages must survive together in that case.
        budget.check()
        current._participant_fences()
        current._check_current()
        with fleet.live_journal(budget):
            budget.check()
            return report
    except BaseException:
        fleet.learner.gate.learner_hydrated=False
        raise


def missing_preparation_pages(fleet,run,model,pages):
    """Obtain real cached bytes before a new hydration budget exists.

    Every cached page still passes its original stage schema/binding/CID
    checks. Assembly and independent full E/F/FAA/READY validation remain on
    the actual hydration path. A cache inventory creates no install proof.
    """
    from mesh.runtime.fleet_cpu_window import preparation_lifetime
    from mesh.runtime.join_provider import READ_TRANSIENTS
    import time
    end=preparation_lifetime(fleet,run)
    while True:
        remaining=(end-time.time_ns()//1_000_000)/1000
        require(remaining>0,D.REFUSED_DEADLINE)
        deadline=time.monotonic()+min(remaining,run['limits']['rpc_query_deadline_ms']/1000)
        try:
            custody = dict(owner='hydration') if P.policy(run)['v'] >= 2 else {}
            result=fleet.client.request('StatePageInventory',dict(model=model, **custody),deadline=deadline)
        except DynError as exc:
            if fleet.client.endpoint.cancel.is_set() or exc.status not in READ_TRANSIENTS:raise
            preparation_lifetime(fleet,run)
            time.sleep(.02)
            continue
        require(type(result) is dict and set(result)=={'missing'}
            and type(result['missing']) is list and all(ids.is_cid(cid) for cid in result['missing'])
            and len(result['missing'])==len(set(result['missing']))
            and set(result['missing'])<=set(pages),D.REFUSED_BINDING)
        preparation_lifetime(fleet,run)
        return result['missing']


def hydrate(fleet,owner):
    """Called after real READY/release, at the physical step-zero boundary."""
    from mesh.runtime.cpu_faa_capture import CpuFaaCapture
    from mesh.runtime.fleet_provider import RankFleetProvider
    from mesh.participant.backends.cpu_owner import CpuOwnerState
    import time
    require(type(fleet) is RankFleetProvider and type(owner) is CpuOwnerState,D.REFUSED_BINDING)
    run=owner.backend.run
    with owner.backend._lock:
        require(owner.backend.steps == 0 and type(getattr(owner.backend,'faa_capture',None)) is CpuFaaCapture,
            D.RETRY_UNAVAILABLE,'actual CPU E/F/FAA installer is unavailable')
        first,second=owner.capture_block(),owner.capture_block()
        require(first.to_bytes() == second.to_bytes(),D.REFUSED_DIGEST)
        faa={name:owner.backend.faa_capture.model.readback(name) for name in ('indexer','router')}
        require(all(owner.backend.faa_capture.model.readback(name) == raw for name,raw in faa.items()),D.REFUSED_DIGEST)
        model,pages=P.prepare(first.to_bytes(),run_object=run,block=0,term=1,fold_seq=1)
        custody = dict(owner='hydration', model=model) if P.policy(run)['v'] >= 2 else {}
        for cid in missing_preparation_pages(fleet,run,model,pages):
            raw=pages[cid]
            require(fleet.client.request('StatePageStage',dict(raw=raw, **custody)) == dict(cid=ids.cid(raw)),D.REFUSED_DIGEST)
        body=dict(model=model,faa=faa,rank_digest=physical_digest(first,run,faa))
        deadline=time.monotonic()+run['limits']['rpc_submit_deadline_ms']/1000
        while True:
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            try:
                return fleet.client.request('CpuHydrate',body,deadline=deadline)
            except DynError as exc:
                # A definite floor/staleness refusal clears the supervisor's
                # gate. Rebuild the entire independent E/F/FAA/READY proof
                # under the SAME original budget and locked physical bytes.
                # Unknown replies, authority and digest refusals remain fatal.
                if (fleet.client.endpoint.cancel.is_set()
                        or exc.status not in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE)):
                    raise
                time.sleep(min(.02,max(0,deadline-time.monotonic())))
                from mesh.runtime.fleet_state_transfer import _missing_pages, stage_local_pages
                retry_pages = pages
                if not custody:
                    # An exclusive-page release deletes the bytes at commit.
                    # A refusal before commit can still have every page.
                    missing = _missing_pages(fleet, model, pages, set(pages), deadline, {})
                    retry_pages = {cid: pages[cid] for cid in missing}
                stage_local_pages(fleet, run, model, retry_pages, deadline, owner='hydration')
