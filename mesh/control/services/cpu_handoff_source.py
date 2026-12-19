"""Authenticated T58 handoff inputs, consumed by the original planner T13.

The accepted signed source carries the original global reservations/receipts.
Importing these copies preclaims only a donor slot; it grants no ownership.
"""
import time

from mesh.control import heads as H, members as M, projection as P, schema as S, txn as T
from mesh.control.client import Cmp
from mesh.control.services.cpu_screen import verify_cut
from mesh.runtime import cpu_handoff as I
from mesh.runtime.cpu_trunk_seed import same_cluster
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError,DynStatus as D

KEY = 'cpu-handoff-input/0'


def _projection_budget(r, deadline):
    """Preserve the enclosing IO allocation and both cancellation sources."""
    from types import SimpleNamespace
    from mesh.runtime.committed_reads import ReadBudget
    local = getattr(r.store, '_local', None)
    inherited = getattr(local, 'deadline', None)
    if inherited is not None: deadline = min(deadline, inherited)
    cancelled = getattr(local, 'cancelled', None)
    cancel = SimpleNamespace(is_set=lambda: r._stop.is_set()
        or cancelled is not None and cancelled.is_set())
    return ReadBudget(deadline, cancel)


def _capacity_rows(counters):
    fields = ('participant_id', 'active_donor_count', 'active_target_count', 'byte_limit', 'block_limit')
    rows = [{key: counter[key] for key in fields} | {'recovery_generation': 0} for counter in counters]
    return cbor.sorted_iarray(rows, ('participant_id',))


def exported_capacity(copy, handoff, snapshot):
    """Recover the T58 payload from the very snapshot used by its projector."""
    I.require(copy['copy_kind'] == 'capacity' and copy['source_domain'] == 'members'
        and copy['source_partition'] == '0' and copy['source_lineage'] == handoff['lineage_id']
        and (copy['dependencies'], copy['source_generation'], copy['source_revision'], copy['decision_digest'])
        == (handoff['dependencies'], handoff['source_generation'], handoff['source_revision'], handoff['source_digest']),
        D.REFUSED_RECEIPT)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(handoff['point'])['body'])
    original = cbor.decode(snapshot)
    S.snapshot_bytes(original)
    keys = {'capacity-counter/'+point[role] for role in ('participant_id', 'target_pid')}
    counters = []
    for row in original:
        if (row['domain'], row['partition']) == ('members', '0') and row['k'] in keys:
            counter = M.CAPACITY_COUNTER.decode(row['row'])
            I.require(row['k'] == 'capacity-counter/'+counter['participant_id'], D.REFUSED_BINDING)
            counters.append(counter)
    I.require(len(counters) == 2, D.REFUSED_RECEIPT)
    payload = cbor.encode(_capacity_rows(counters))
    I.require(ids.sha256(payload) == copy['payload_digest'], D.REFUSED_DIGEST)
    return payload


def verify(raw, *, run, fetch, control_key):
    value, head, rows = verify_cut(raw,run=run,fetch=fetch,control_key=control_key,
        schema=S.CPU_HANDOFF_INPUT,source_domain='members')
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(value['point'])['body'])
    I.require(value['attempt_id'] == ids.sha256(value['point'])[:16].hex(),D.REFUSED_ATTEMPT)
    from mesh.control.services.planner import OWN
    I.require({('ownership','0','own/0'),('ownership','0','head/0')} <= rows.keys(),D.RETRY_UNAVAILABLE)
    own = OWN.decode(rows['ownership','0','own/0'])
    I.verify(value['point'],run=run,own=own,head_raw=rows['ownership','0','head/0'],fetch=fetch,retain_pages=False)
    counters, reservations = [], []
    for role,pid in (('donor',point['participant_id']),('target',point['target_pid'])):
        rid = role+'-'+value['attempt_id']
        expected_keys={('members','0',k) for k in ('capacity-counter/'+pid,S.rest('capacity-reservation',pid,rid),
            'op/'+T.q_key('capacity',pid,rid,'reserve'))}
        I.require(expected_keys <= rows.keys(),D.RETRY_UNAVAILABLE,'original handoff reservations not yet accepted')
        reservation = M.CAPACITY_RESERVATION.decode(rows['members','0',S.rest('capacity-reservation',pid,rid)])
        counter = M.CAPACITY_COUNTER.decode(rows['members','0','capacity-counter/'+pid])
        expected = dict(v=1,term=1,participant_id=pid,incarnation=1,reservation_id=rid,
            workflow_id=value['attempt_id'],destination_partition='ownership/0',block=0,slot_kind=role,state='RESERVED')
        expected['capacity_proof'] = M.digest({k:expected[k] for k in
            ('participant_id','incarnation','reservation_id','slot_kind','block')})
        I.require(reservation == expected,D.REFUSED_CAPACITY)
        I.require(counter['participant_id'] == pid and counter['active_'+role+'_count'] > 0
            and counter['byte_limit'] == run['state_paging']['max_state_bytes']
            and counter['block_limit'] == run['cpu_ownership']['max_blocks_per_subject'],D.REFUSED_CAPACITY)
        q = T.q_key('capacity',pid,rid,'reserve')
        receipt = S.OPERATION_RECEIPT.decode(rows['members','0','op/'+q])
        I.require(receipt['q'] == q and receipt['result'] == 'OK'
            and S.binding_of(receipt) == S.binding_of(run)
            and receipt['payload_hash'] == T.payload_hash(reservation)
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q','payload_hash','result','affected_keys')})
            and {'capacity-counter/'+pid,S.rest('capacity-reservation',pid,rid)} <= set(receipt['affected_keys']),
            D.REFUSED_RECEIPT)
        counters.append(counter)
        reservations.append(reservation)
    return value,head,rows,_capacity_rows(counters),reservations


def selected_keys(point,attempt):
    keys = [('ownership','0','own/0'),('ownership','0','head/0')]
    for role,pid in (('donor',point['participant_id']),('target',point['target_pid'])):
        rid = role+'-'+attempt
        keys += [('members','0',k) for k in ('capacity-counter/'+pid,
            S.rest('capacity-reservation',pid,rid),'op/'+T.q_key('capacity',pid,rid,'reserve'))]
    return keys


def import_inputs(copies,raw,*,source,control_key,ownership):
    """Original CommittedCopies T58 receipt, cursor and source-proj election."""
    from mesh.control.services.cpu_ownership import CpuOwnership
    from mesh.control.services.planner import SLOT
    I.require(type(ownership) is CpuOwnership and ownership.raw == S.RUN_OBJECTS.encode(copies.ro),D.REFUSED_POLICY)
    I.require(copies.p.domain == 'ownership' and copies.p.partition == '0'
        and source['domain'] == 'members' and source['partition'] == '0',D.REFUSED_BINDING)
    value,head,rows,capacities,reservations = verify(raw,run=copies.ro,fetch=copies.read_blob,control_key=control_key)
    point = S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(value['point'])['body'])
    donor,target = point['participant_id'],point['target_pid']
    dk = 'donor-slot/'+donor
    keys = ['capacity-copy','safe-point/0',dk,'target-slot/'+target]
    keys += ['reservation-copy/'+v['reservation_id'] for v in reservations]
    keys += [k for pid in (donor,target) for k in ownership.keys(pid,1)]
    def validate(reads,tx,raw,src):
        I.require((src['generation'],src['revision'],src['decision_digest'],src['dependencies']) ==
            (value['source_generation'],value['source_revision'],value['source_digest'],value['dependencies']),D.REFUSED_BINDING)
        verify(raw,run=copies.ro,fetch=copies.read_blob,control_key=control_key)
        I.require(ids.cid(reads.get('policy').value) == head['policy_cid'],D.REFUSED_POLICY)
        now = time.time_ns()//1_000_000
        I.require(now < point['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
        for pid in (donor,target):ownership.authorize(tx,reads,copies.ro,pid,1,now_ms=now)
        # Pin the actual original MODs and bytes. These rows share the same
        # sealed etcd cluster; a source signature alone cannot fence this CAS.
        source_revisions={(s['domain'],s['partition']):s['revision'] for s in cbor.decode(copies.read_blob(value['source_vector_cid']))}
        selected = selected_keys(point, value['attempt_id'])
        pointer_key = S.Partition(copies.ro['run_id'], 'services').key('heads/current')
        absolute = [S.Partition(copies.ro['run_id'], d, p).key(k) for d, p, k in selected]
        current_rows, _ = copies.store.get_many([*absolute, pointer_key])
        for (d, p, k), key in zip(selected, absolute, strict=True):
            original = rows[d,p,k]
            row = current_rows[key]
            I.require(row is not None and row.value == original and row.mod_revision <= source_revisions[d,p],D.REFUSED_PREDECESSOR)
            origin = T.Txn(S.Partition(copies.ro['run_id'],d,p)).row(k,row)
            tx.compares.extend(origin.compares)
        pointer = current_rows[pointer_key]
        current = None if pointer is None else S.HEADS_CURRENT.decode(pointer.value)
        I.require(current is not None and (current['seq'],current['body_cid']) ==
            (head['seq'],ids.cid(S.CONTROL_HEAD.encode(head))),D.HEAD_BELOW_FLOOR)
        tx.compares.extend((Cmp(pointer.key,'MOD','EQUAL',pointer.mod_revision),Cmp(pointer.key,'VALUE','EQUAL',pointer.value)))
        capraw = cbor.encode(capacities)
        cap = dict(v=1,term=1,copy_kind='capacity',source_domain='members',source_partition='0',
            source_lineage=copies.binding['lineage_id'],source_generation=src['generation'],
            source_revision=src['revision'],decision_digest=src['decision_digest'],payload_cid=ids.cid(capraw),
            payload_digest=ids.sha256(capraw),dependencies=src['dependencies'])
        I.require(reads.get('target-slot/'+target) is None and reads.get(dk) is None,D.REFUSED_CAPACITY)
        for k in keys[:4]:tx.row(k,reads.get(k))
        tx.put('capacity-copy',P.SOURCE_COPY.encode(cap)).put('safe-point/0',value['point'])
        for reservation in reservations:
            k='reservation-copy/'+reservation['reservation_id']
            I.require(reads.get(k) is None,D.REFUSED_PREDECESSOR)
            tx.absent(k).put(k,M.CAPACITY_RESERVATION.encode(reservation))
        tx.put(dk,SLOT.encode(dict(v=1,participant_id=donor,incarnation=1,reservation_id='donor-'+value['attempt_id'],
            workflow_id=value['attempt_id'],attempt_id=value['attempt_id'],block=0)))
    return copies._import(KEY,raw,source,keys,validate,immutable=True)


class CpuHandoffProjection:
    def __init__(self,runtime,guard,ownership):
        same_cluster(runtime)
        self.r,self.guard,self.ownership = runtime,guard,ownership
        self.p = S.Partition(runtime.ro['run_id'],'ownership')
        T.require_service(guard,self.p,'source-proj')

    def _retire_obsolete(self,path,saved,*,deadline):
        """Original receipt absence AND a permanently moved pinned head.

        Every possible original import compares heads/current with the saved
        signed source. A linearizable newer accepted pointer plus absent live
        and archived original receipt proves that conjunction cannot commit,
        including a delayed original etcd request. No unchanged/unknown source
        or pending receipt gets another budget. The donor point keeps its own
        original signed lifetime even when a NEW source input is later built.
        """
        r=self.r
        budget=_projection_budget(r,deadline)
        budget.check()
        # Authenticate even an expired local preparation before using its
        # pinned source identity as a proof of impossible commit. This pure
        # original-source check grants no new authorization or signing time.
        value,_,_,_,_=verify(saved['raw'],run=r.ro,fetch=r.sink.required_get,
            control_key=r.plan.control_service_pubkey)
        source=dict(domain='members',partition='0',lineage_id=r.binding['lineage_id'],
            generation=value['source_generation'],revision=value['source_revision'],
            decision_digest=value['source_digest'],dependencies=value['dependencies'])
        payload=dict(key=KEY,value=saved['raw'],source=source,**S.binding_of(r.binding))
        q=T.q_key('copy',T.payload_hash(payload).hex())
        receipt_key=self.p.key('op/'+q)
        pointer_key=r.services_partition.key('heads/current')
        with r.store.request_deadline(budget.deadline),r.store.request_cancellation(budget.cancel),budget.locked(r._head_lock):
            keys=[receipt_key,pointer_key,self.p.key(KEY),self.p.key('source/'+KEY)]
            rows,revision=r.store.get_many(keys)
            if rows[receipt_key] is not None or T.archived_receipt(r.store,self.p,q,revision) is not None:return False
            if rows[self.p.key(KEY)] is not None or rows[self.p.key('source/'+KEY)] is not None:return False
            pointer=rows[pointer_key]
            if pointer is None:return False
            current=S.HEADS_CURRENT.decode(pointer.value)
            accepted=r.current_head()
            if (current['seq']<=value['source_generation'] or accepted is None
                    or current['seq']!=accepted.head['seq']
                    or current['body_cid']!=ids.cid(S.CONTROL_HEAD.encode(accepted.head))):return False
            from mesh.runtime.fleet_owner import OwnerRpcJournal
            if saved['boot']!=OwnerRpcJournal._boot_identity():return False
            I.require(path.is_file() and not path.is_symlink()
                and path.read_bytes()==cbor.encode(saved),D.PAYLOAD_FORK)
            budget.check()
            path.unlink()
            return True

    def project(self,signed,*,deadline):
        budget=_projection_budget(self.r,deadline)
        # The preparation and original CAS reread the same signed snapshot.
        # Share byte arithmetic only for the lifetime of this projection.
        with (self.r.store.request_deadline(budget.deadline),
              self.r.store.request_cancellation(budget.cancel), cbor.decoding_scope()):
            budget.check()
            result=self._project(signed,deadline=budget.deadline,cancel=budget.cancel)
            budget.check()
            return result

    def _prepare(self, path, signed, point, attempt, expiry, budget):
        from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
        from mesh.runtime.backbone.dyn_relay.runtime import atomic_write
        from mesh.runtime.committed_reads import CommittedReads
        from mesh.runtime.fleet_owner import OwnerRpcJournal

        r = self.r
        envelope.verify('cpu-handoff-safe-point', signed, I.subject(r.ro, point['participant_id'])['node_pubkey'])
        required_rows = selected_keys(point, attempt)
        with budget.locked(r._head_lock):
            if path.exists():
                return
            accepted = r.current_head()
            I.require(accepted is not None, D.HEAD_STALE)
        # The cut checks this original floor before and after authenticating
        # its closure. T43 can publish while those immutable bytes are read.
        cut = CommittedReads(RelayReadKeeper(r), fetch=r.sink.required_get)._cut(
            binding=r.binding, participant_id=point['participant_id'], incarnation=1,
            deadline=budget.deadline, cancel=budget.cancel, expected_head=accepted.head_cid)
        # The authenticated point can arrive before the signed cut carries
        # both reservations. Only a successor can supply the missing rows.
        I.require(all(key in cut._rows for key in required_rows), D.RETRY_UNAVAILABLE,
            'original handoff reservations not yet accepted')
        src = cut._source('members', '0')
        bundle = cut._head['head_bundle_cid']
        snapshot = cut._bundle['snapshot_cid']
        vector = cut._bundle['source_vector_cid']
        records = (
            ('control-head', cut.head_cid, accepted.head_env),
            ('head-bundle', bundle, cut.blob(bundle)),
            ('snapshot', snapshot, cut.blob(snapshot)),
            ('source-vector', vector, cut.blob(vector)),
        )

        deps = S.dependency_vector_bytes(cbor.sorted_iarray(
            [dict(cid=cid, record=label) for label, cid, _ in records], ('cid',)))
        for _, cid, data in records:
            r.sink.put(cid, data)
        deps_cid = ids.cid(deps)
        r.sink.put(deps_cid, deps)
        raw = S.CPU_HANDOFF_INPUT.encode(dict(v=2, **S.binding_of(r.ro),
            source_generation=cut._head['seq'], source_revision=src['revision'],
            source_digest=src['digest'], dependencies=deps_cid, source_head_cid=cut.head_cid,
            bundle_cid=bundle, snapshot_cid=snapshot, source_vector_cid=vector,
            point=signed, attempt_id=attempt))

        def fetch(cid):
            budget.check()
            return r.sink.required_get(cid)

        _, _, _, capacities, _ = verify(raw, run=r.ro, fetch=fetch, control_key=r.plan.control_service_pubkey)
        capraw = cbor.encode(capacities)
        r.sink.put(ids.cid(capraw), capraw)
        with budget.locked(r._head_lock):
            # Only the first verified current source owns the durable deadline.
            if path.exists():
                return
            cut._participant_fences()
            cut._check_current()
            I.require(r.clock() < expiry, D.REFUSED_DEADLINE)
            saved = dict(raw=raw, deadline=cbor.f64be(budget.deadline), boot=OwnerRpcJournal._boot_identity())
            atomic_write(path, cbor.encode(saved))

    def _project(self,signed,*,deadline,cancel):
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        r=self.r
        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(signed)['body'])
        expiry=point['original_deadline_unix_ms']
        for pid in (point['participant_id'],point['target_pid']):
            subject=I.subject(r.ro,pid)
            measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
                subject['measurement'],subject['node_pubkey']).body_bytes)
            I.require(S.binding_of(measurement) == S.binding_of(r.ro)
                and (measurement['participant_id'],measurement['incarnation'],measurement['execution_profile']) ==
                    (pid,1,r.ro['execution_profile']),D.REFUSED_BINDING)
            expiry=min(expiry,measurement['expiry_unix_ms'])
        # These bounds only narrow IO. The original full point/source and
        # both current CPU authorizations still run inside the T58 builder.
        # Keep BOTH signed subject lifetimes through its final CAS, even
        # when the donor point itself remains live. Receipt resolution below
        # still precedes any expired preparation retry; no receipt is erased.
        deadline=min(deadline,time.monotonic()+max(0,expiry-r.clock())/1000)
        attempt=ids.sha256(signed)[:16].hex()
        path=r.sink.directory/('cpu-handoff-input.'+attempt+'.cbor')
        if not path.exists():
            self._prepare(path, signed, point, attempt, expiry, ReadBudget(deadline, cancel))
        # Load the winner's exact bytes, including on a concurrent replay.
        I.require(path.is_file() and not path.is_symlink() and path.stat().st_size <= S.BULK_BYTES,D.REFUSED_LIMIT)
        saved=cbor.decode(path.read_bytes())
        raw=saved['raw']
        value=S.CPU_HANDOFF_INPUT.decode(raw)
        I.require(value['point'] == signed,D.PAYLOAD_FORK)
        source=dict(domain='members',partition='0',lineage_id=r.binding['lineage_id'],generation=value['source_generation'],
            revision=value['source_revision'],decision_digest=value['source_digest'],dependencies=value['dependencies'])
        payload=dict(key=KEY,value=raw,source=source,**S.binding_of(r.binding))
        found=T.resolve_unknown(r.store,self.p,T.q_key('copy',T.payload_hash(payload).hex()),T.payload_hash(payload),attempts=1)
        if found.ok:return found
        I.require(found.status == D.UNKNOWN_COMMIT,found.status)
        if saved['boot']!=OwnerRpcJournal._boot_identity() or time.monotonic()>=cbor.from_f64be(saved['deadline']):
            self._retire_obsolete(path,saved,deadline=deadline)
            raise DynError(D.UNKNOWN_COMMIT,
                'original source import expired; no old request was rebudgeted')
        # Exact source authentication is repeated inside the original CAS;
        # import_inputs also attaches all current original/CPU guards there.
        def current(request):
            I.require(request == payload,D.PAYLOAD_FORK)
            verify(raw,run=r.ro,fetch=r.sink.required_get,control_key=r.plan.control_service_pubkey)
            return True
        copies=H.CommittedCopies(r.store,self.p,dict(v=1,**S.binding_of(r.binding)),r.ro,leader=self.guard,
            verify_source=current,read_blob=r.sink.required_get,supported_run_versions=(2,))
        with r.store.request_deadline(min(deadline,cbor.from_f64be(saved['deadline']))):
            out=import_inputs(copies,raw,source=source,control_key=r.plan.control_service_pubkey,ownership=self.ownership)
        if out.status in (D.HEAD_BELOW_FLOOR,D.REFUSED_PREDECESSOR):
            self._retire_obsolete(path,saved,deadline=deadline)
        return out


class CpuHandoffInputGuard:
    """Current local T58 cursor plus original global reservations in T13."""
    def __init__(self,runtime):self.r=runtime

    def keys(self):return [KEY,'source/'+KEY]

    def conjoin(self,tx,reads,own,head):
        r=self.r
        row=reads.get(KEY)
        cursor=reads.decoded('source/'+KEY,M.PROJECTION_CURSOR)
        I.require(row is not None and cursor is not None,D.REFUSED_RECEIPT)
        from .cpu_work_batch import dependency_vector
        source = S.CPU_HANDOFF_INPUT.decode(row.value)

        def fetch(cid):
            if cid == source['dependencies']:
                # Only the projector stores this derivative. verify_cut still
                # checks its CID and rereads every original it names.
                vector = r.sink.required_get(cid)
                if vector is None:
                    return dependency_vector(source, schema=S.CPU_HANDOFF_INPUT)
                return vector
            return r._cpu_source_blob(cid)

        value,_,rows,capacities,reservations=verify(row.value,run=r.ro,fetch=fetch,
            control_key=r.plan.control_service_pubkey)
        point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(value['point'])['body'])
        I.require(reads.get('safe-point/0').value == value['point'] and point['own_term'] == own['term']
            and point['head_digest'] == ids.sha256(cbor.encode(head)),D.REFUSED_PREDECESSOR)
        I.require(cursor['source_generation'] == cursor['floor_generation'] == value['source_generation']
            and cursor['source_revision'] == value['source_revision'] and cursor['source_digest'] == value['source_digest']
            and cursor['source_lineage'] == r.ro['lineage_id'] and cursor['source_partition'] == '0'
            and cursor['dependencies'] == value['dependencies'],D.REFUSED_PREDECESSOR)
        cap=reads.decoded('capacity-copy',P.SOURCE_COPY)
        capraw=cbor.encode(capacities)
        I.require(cap is not None and cap['payload_cid'] == ids.cid(capraw)
            and cap['payload_digest'] == ids.sha256(capraw) and cap['source_generation'] == value['source_generation']
            and cap['source_revision'] == value['source_revision'] and cap['decision_digest'] == value['source_digest']
            and cap['dependencies'] == value['dependencies'],D.REFUSED_CAPACITY)
        for reservation in reservations:
            key='reservation-copy/'+reservation['reservation_id']
            I.require(reads.decoded(key,M.CAPACITY_RESERVATION) == reservation,D.REFUSED_CAPACITY)
        # T13 already compares own/head. Read both members' reservations,
        # counters and receipts at one revision, then fence each row in the CAS.
        member_keys = [key for domain, _, key in selected_keys(point, value['attempt_id']) if domain == 'members']
        originals = T.read(r.store, r.members_partition, member_keys)
        for key in member_keys:
            original = originals.get(key)
            I.require(original is not None and original.value == rows['members', '0', key]
                and original.mod_revision <= value['source_revision'], D.REFUSED_PREDECESSOR)
            tx.compares.extend(T.Txn(r.members_partition).row(key, original).compares)
        tx.row(KEY,row).row('source/'+KEY,reads.get('source/'+KEY))
        return capraw
