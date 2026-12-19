"""Original candidate input from real historical etcd, plus full current checks.

The revision is an authenticated lookup hint, never authority. No historical
row is submitted in a transaction; current T25 still owns its original CAS.
"""
import time
from contextlib import nullcontext
from types import SimpleNamespace
from mesh.control import schema as S,txn as T
from mesh.control.client import Compacted,StoreError,StoreUnavailable
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.cpu_faa_replay import replay_scope
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynError,DynStatus as D


def verify_original(source,signed,*,source_revision,deadline):
    from mesh.runtime.committed_reads import ReadBudget
    r=source.runtime
    inherited=getattr(getattr(r.store,'_local',None),'deadline',None)
    if inherited is not None:deadline=min(deadline,inherited)
    cancelled=getattr(getattr(r.store,'_local',None),'cancelled',None)
    cancel=SimpleNamespace(is_set=lambda:r._stop.is_set() or cancelled is not None and cancelled.is_set())
    budget=ReadBudget(deadline,cancel)
    # Pin the original identity, then replay without monopolizing adoption
    # and unrelated source reads. Arithmetic grants no permission. The final
    # locked checks below must still prove this EXACT head and every current
    # source row unchanged; a concurrent successor refuses this request.
    with r._head_lock.priority(),r.store.request_deadline(deadline),cbor.decoding_scope(),replay_scope():
        with budget.locked(r._head_lock):
            expected_head=r.current_head().head_cid
        result=_verify(source,signed,source_revision=source_revision,deadline=deadline,
            expected_head=expected_head,budget=budget)
        budget.check()
        return result


def _retain_screen(source,reads):
    """Supply exact T43 proof bytes cited by a real T58 screen row.

    This follows one committed head-delivery key, never an arbitrary CID
    endpoint, and does not offer/adopt the older head or change a floor.
    The owning full screen validator still checks every field below.
    """
    from mesh.control import head_delivery
    from mesh.control.services.cpu_screen import KEY
    from mesh.control.services.cpu_work_batch import dependency_vector
    row=reads.get(KEY)
    require(row is not None,D.RETRY_UNAVAILABLE)
    screen=S.CPU_SCREEN_CUT.decode(row.value)
    require(S.binding_of(screen)==S.binding_of(source.runtime.ro),D.WRONG_RUN)
    vector=dependency_vector(screen,schema=S.CPU_SCREEN_CUT)
    require(ids.cid(vector)==screen['dependencies'],D.REFUSED_DIGEST)
    fields=('source_head_cid','bundle_cid','snapshot_cid','source_vector_cid')
    r=source.runtime
    missing=[screen[field] for field in fields if r.sink.required_get(screen[field]) is None]
    if missing:
        doc=head_delivery.read(r.store,r.services_partition,screen['source_generation'],reads.revision)
        head=S.CONTROL_HEAD.decode(envelope.verify('control-head',doc['head'],r.plan.control_service_pubkey).body_bytes)
        require(ids.cid(doc['head'])==screen['source_head_cid']
            and S.binding_of(head)==S.binding_of(r.ro)
            and head['seq']==screen['source_generation'] and head['head_bundle_cid']==screen['bundle_cid']
            and head['run_object_cid']==ids.cid(source.ownership.policy.signed),D.REFUSED_BINDING)
        blobs=dict(doc['blobs']);blobs[ids.cid(doc['head'])]=doc['head']
        bundle_raw=blobs.get(screen['bundle_cid'])
        require(type(bundle_raw) is bytes and ids.cid(bundle_raw)==screen['bundle_cid'],D.REFUSED_DIGEST)
        bundle=S.HEAD_BUNDLE.decode(bundle_raw)
        require(bundle['seq']==head['seq'] and bundle['snapshot_cid']==screen['snapshot_cid']
            and bundle['source_vector_cid']==screen['source_vector_cid'],D.REFUSED_BINDING)
        for cid in missing:
            raw=blobs.get(cid)
            require(type(raw) is bytes and len(raw)<=S.BULK_BYTES and ids.cid(raw)==cid,D.REFUSED_DIGEST)
            r.sink.put(cid,raw)
    r.sink.put(screen['dependencies'],vector)


def _verify(source,signed,*,source_revision,deadline,expected_head,budget):
    r,rounds=source.runtime,source.rounds
    L.work_policy(r.ro)
    require(type(source_revision) is int and source_revision>0 and time.monotonic()<deadline,D.REFUSED_DEADLINE)
    verified=envelope.verify('faa-state',signed,r.plan.control_service_pubkey)
    metadata=S.FAA_STATE_METADATA.decode(verified.body_bytes)
    require(S.binding_of(metadata)==S.binding_of(r.ro) and
        (metadata['term'],metadata['version'])==(2,1),D.REFUSED_BINDING)
    name=metadata['name']
    trace = getattr(r, 'trace', None)
    def timing(stage):
        return trace.stage(stage, method=name) if trace is not None else nullcontext()
    keys=rounds.keys(name)
    live=T.read(r.store,r.services_partition,keys)
    require(source_revision<=live.revision,D.REFUSED_PREDECESSOR)
    source.authorize(T.Txn(live.partition),live)
    historical={}
    try:
        # Key discovery also uses the original historical rows, including
        # original receipt replicas. Never replace those selectors with a
        # later work batch or repair's current keys.
        historical_store=SimpleNamespace(get=lambda key:r.store.get(key,revision=source_revision),
            get_many=lambda keys,**_:r.store.get_many(keys,revision=source_revision))
        keys=rounds.keys(name,store=historical_store)
        require(len(keys)<=r.ro['limits']['max_txn_ops'],D.REFUSED_LIMIT)
        require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
        # One read-only range transaction, with EVERY range pinned to the
        # same original revision. No row fields are fabricated and no old
        # comparison/write is submitted. All current checks below still run.
        absolute=[r.services_partition.key(key) for key in keys]
        historical,selected=r.store.get_many(absolute,revision=source_revision)
        require(selected==source_revision and set(historical)==set(absolute),D.REFUSED_RECEIPT)
        require(time.monotonic()<deadline,D.REFUSED_DEADLINE)
    except (Compacted,StoreError,StoreUnavailable) as exc:
        raise DynError(D.RETRY_UNAVAILABLE,'original candidate source unavailable') from exc
    original=T.Reads(r.services_partition,source_revision,historical)
    _retain_screen(source,original)
    with timing('cpu-faa.candidate-accepted-source'):
        acceptances,cut=rounds.accepted_source(name,deadline=deadline,expected_head=expected_head)
    with timing('cpu-faa.candidate-historical-replay'):
        candidate=rounds.compute(name,original,tx=T.Txn(original.partition),
            acceptances=acceptances,sign_metadata=False)
    expected={field.name:candidate['record'][field.name] if field.name!='v' else 2
        for field in S.FAA_STATE_METADATA.fields}
    require(verified.body_bytes==S.FAA_STATE_METADATA.encode(expected),D.REFUSED_BINDING,
        'candidate differs from its original historical source')
    # Repeat ALL source/signature/work/numerical/weight/live-lease/fence and
    # policy checks at a new CURRENT cut. Private arithmetic alone is reused
    # inside this request; no permission or result survives it.
    while True:
        budget.check()
        current_keys=rounds.keys(name)
        current=T.read(r.store,r.services_partition,current_keys)
        _retain_screen(source,current)
        with timing('cpu-faa.candidate-current-replay'):
            actual=rounds.compute(name,current,tx=T.Txn(current.partition),
                acceptances=acceptances,sign_metadata=False)
        require(actual['raw']==candidate['raw'] and actual['canonical']==candidate['canonical']
            and actual['requests']==candidate['requests'],D.REFUSED_DIGEST,
            'original candidate no longer has the same current numerical decisions')
        with budget.locked(r._head_lock):
            cut._participant_fences();cut._check_current()
            stable=T.read(r.store,r.services_partition,current_keys)
            budget.check()
            if stable.rows!=current.rows:
                # No verified result or receipt exists yet. Supply the real
                # current rows and repeat EVERY source/signature/work/math/
                # weight/lease/fence check in this SAME original allocation.
                # Historical replay and the producer's signature never change.
                continue
            # Retain and verify the ORIGINAL producer envelope; never re-sign
            # or replace its metadata with a newly computed current candidate.
            verified=r.trust.verify_faa_state(signed,elected_signer_kid=ids.kid(r.plan.control_service_pubkey),
                expected=expected,state=candidate['raw'],bulk_cap=S.BULK_BYTES)
            # Re-read EVERY original current row, including the batch and receipt
            # selectors. A change during final signature verification still
            # refuses this invocation; it cannot enter the pure replay loop.
            closing=T.read(r.store,r.services_partition,current_keys)
            require(closing.rows==current.rows,D.REFUSED_PREDECESSOR,'current candidate source changed during verification')
            source.authorize(T.Txn(closing.partition),closing)
            for subject in r.ro['cpu_execution']['subjects']:
                source.ownership.authorize(T.Txn(closing.partition),closing,r.ro,
                    subject['participant_id'],1,now_ms=r.clock())
            cut._participant_fences();cut._check_current()
            budget.check()
            return verified
