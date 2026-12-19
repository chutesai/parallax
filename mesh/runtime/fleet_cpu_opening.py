"""Original CPU step-zero READY driver over the existing supervisor MAC.

No successful transport result releases training. Both physical ACKs are
imported by the publication leader and then independently observed at a current
authenticated cut. F, both FAA states and T-46.G remain required for release.
"""
import time
from pathlib import Path
from types import SimpleNamespace

from mesh.control import projection as P, schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


def attempt(binding,own):
    return ids.sha256(cbor.encode(dict(**S.binding_of(binding),block=0,
        holder_pid=own['holder_pid'],holder_inc=own['holder_inc'],own_term=own['term']))).hex()[:32]


def opening_assignment(snapshot,run):
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.runtime.fleet_handoff import validate_geometry
    require(S.RUN_OBJECTS.encode(snapshot['run_object']) == S.RUN_OBJECTS.encode(run),D.REFUSED_BINDING)
    assignment = BlockAssignment.from_bytes(snapshot['assignment'])
    require(assignment.binding == S.binding_of(run),D.WRONG_RUN)
    validate_geometry(assignment.geometry,run)
    return assignment


def observe_ready(fleet,body,*,deadline):
    from mesh.control.services.genesis_producers import GenesisProducers
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    from mesh.runtime.dyn_ownership.receipts import validate_set
    require(body == {} and 'cpu_ownership' in fleet.learner.run_object,D.REFUSED_POLICY)
    sources = GenesisProducers(fleet.reads)
    cut = sources.cut(deadline=deadline)
    own,head = sources.own(cut,0).value,sources.head(cut,0)
    origin = sources.assignment_receipt(cut,0)
    a = attempt(cut.binding,own)
    member = cut.current_participant(own['holder_pid']).value
    class SignedReady:
        @staticmethod
        def decode(raw):
            return S.ownership_schema('ready',cut._run).decode(envelope.verify('ready',raw,member['node_pubkey']).body_bytes)
    key, receipt_key = S.rest('ready',0,a),S.rest('receipt','ready',0,a)
    try:
        ready = cut.record('ownership',key,SignedReady)
    except DynError as exc:
        if exc.status != D.REFUSED_STATE: raise
        cut._check_current()
        return dict(ready=b'')
    value = SignedReady.decode(ready.raw)
    require(S.binding_of(value) == cut.binding and (value['block'],value['target_pid'],value['target_inc'],
        value['expected_own_term'],value['cut_fold_seq']) == (0,own['holder_pid'],own['holder_inc'],1,1)
        and value.get('head_digest') == ids.sha256(head.raw) and origin.assigned_unix_ms <= time.time_ns()//1_000_000,
        D.REFUSED_RECEIPT)
    receipt_set = cut.record('ownership',receipt_key,RECEIPT_SET)
    class Copies:
        def get(self,k):
            return SimpleNamespace(value=cut.record('ownership',k,P.SOURCE_COPY).raw)
    validate_set(Copies(),receipt_set=receipt_set.raw,binding=cut.binding,kind='ready',block=0,
        attempt_id=a,raw=ready.raw,body=value,read_blob=cut.blob)
    q = T.q_key('opening-ready',0,a)
    receipt = cut.record('ownership','op/'+q,S.OPERATION_RECEIPT)
    require(S.binding_of(receipt.value) == cut.binding and receipt.value['q'] == q
        and receipt.value['result'] == 'OK' and receipt.value['payload_hash'] ==
            T.payload_hash(dict(ready=ready.raw,receipt_set=receipt_set.raw))
        and {key,receipt_key} <= set(receipt.value['affected_keys'])
        and receipt.value['decision_digest'] == T.payload_hash({k:receipt.value[k]
            for k in ('q','payload_hash','result','affected_keys')}),D.REFUSED_RECEIPT)
    with fleet.journal.lock:
        local = fleet.journal.db.execute('SELECT state_digest FROM trainer_cpu_initial_install WHERE head_digest=?',
            (ids.sha256(head.raw),)).fetchone()
    require(local is not None and local[0] == value['state_digest'],D.REFUSED_DIGEST,
        'committed READY differs from independently measured local initial install')
    cut._participant_fences()
    cut._check_current()
    return dict(ready=ready.raw,receipt_digest=ids.sha256(receipt.raw),
        state_digest=value['state_digest'],source_head_cid=cut.head_cid)


class CpuStep0Ready:
    def __init__(self,fleet,owner,path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.fleet,self.owner,self.run = fleet,owner,owner.backend.run
        self.journal = OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_ready (id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            saved = self.journal.db.execute('SELECT raw FROM cpu_ready WHERE id=1').fetchone()
            self.value = None if saved is None else cbor.decode(saved[0])
            require(self.value is None or self.value['run'] == S.RUN_OBJECTS.encode(self.run),D.PAYLOAD_FORK)
            require(self.value is None or 'copy_index' in self.value,D.UNKNOWN_COMMIT,
                'original READY journal protocol unavailable')
        except BaseException:
            self.journal.close()
            raise

    def save(self):
        self.journal.db.execute('INSERT OR REPLACE INTO cpu_ready VALUES (1,?)',(cbor.encode(self.value),))

    def retry(self,call,deadline):
        while True:
            require(time.monotonic() < deadline,D.UNKNOWN_COMMIT)
            try: return call()
            except DynError as exc:
                if self.fleet.client.endpoint.cancel.is_set(): raise
                if exc.status not in (D.RETRY_UNAVAILABLE,D.RETRY_NOT_LEADER,D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.UNKNOWN_COMMIT): raise
                time.sleep(min(.02,max(0,deadline-time.monotonic())))

    def preparation_target(self,peer):
        if 'cpu_lifecycle' in self.run:
            from mesh.runtime.fleet_cpu_window import await_preparation_target
            # A standby can prove the target's live eligibility while that
            # physical disk still has an older head. Require the recipient's
            # OWN full current proof before funding its immutable READY RPC.
            # Its publisher must share that cut too; a lagging recipient and
            # learner can otherwise agree on a head the publisher has left.
            return await_preparation_target(self.fleet,self.run,peer,exact=True,all_current=True)
        # Original non-lifecycle preparation still obtains a complete current
        # target proof; it cannot adopt the CPU lifecycle's signed timing.
        result=self.fleet.client.request('OwnerRelays',dict(peer_id=peer))
        require(result['relay']['peer_id'] == peer,D.NOT_IN_RELAY_SET)
        return result

    def publish(self, *, deadline_limit=float('inf')):
        v = self.value
        if v['phase'] == 'ready':
            if not v['ready']:
                deadline = cbor.from_f64be(v['deadline'])
                with self.owner.backend._lock:
                    require(self.owner.backend.steps == 0,D.REFUSED_STATE)
                    v['pending'] = self.retry(lambda:self.fleet.prepare_opening_ready(block=0,
                        geometry=self.owner.geometry,state_reader=self.owner.capture_block,
                        step=0,deadline=deadline,**(dict(prepared_state=v['prepared_state'])
                            if 'prepared_state' in v else {})),deadline)
                v['ready'] = v['pending']['ready']
                self.save()
            while len(v['receipts']) < len(v['peers']):
                copy_index = len(v['receipts'])
                if v['copy_index'] < copy_index:
                    # A confirmed physical copy closes that original RPC.
                    # The next distinct recipient gets its own original auth,
                    # handle and budget; ambiguous sends never take this edge.
                    self.fleet.retire(v['pending'])
                    v.update(copy_index=copy_index,pending=b'',deadline=b'')
                    self.save()
                if not v['deadline']:
                    # Only a confirmed previous copy reaches this edge. The
                    # new distinct recipient's actual native proof must exist
                    # BEFORE its first deadline/authentication is prepared.
                    # Existing/unknown sends retain their original bytes and
                    # budget and never enter another target preparation.
                    require(not v['pending'],D.UNKNOWN_COMMIT)
                    self.preparation_target(v['peers'][copy_index])
                    v['deadline'] = cbor.f64be(min(deadline_limit,
                        time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000))
                    self.save()
                deadline = cbor.from_f64be(v['deadline'])
                require(deadline <= deadline_limit, D.PAYLOAD_FORK)
                if not v['pending']:
                    request = dict(v=1,kind='ready',attempt_id=envelope.open_envelope(v['ready'])['_body']['attempt_id'],
                        ready=v['ready'])
                    v['pending'] = self.retry(lambda:self.fleet.prepare('DynPublication','Ack',request,
                        deadline=deadline),deadline)
                    self.save()
                peer = v['peers'][copy_index]
                def send():
                    result = self.fleet.send(v['pending'],peer_id=peer)
                    require(D(result['status']) in SUCCESS,D(result['status']))
                    return result['body']
                signed = self.retry(send,deadline)
                receipt = envelope.verify('durability-receipt',signed,ids.pubkey_from_peer_id(peer)).body
                require(receipt['replica'] == peer and receipt['bytes_cid'] == ids.cid(v['ready'])
                    and receipt['readback_digest'] == ids.sha256(v['ready']),D.REFUSED_RECEIPT)
                v['receipts'].append(signed)
                self.save()
            self.fleet.retire(v['pending'])
            v.update(phase='import',pending=b'',deadline=b'',reply=b'')
            self.save()
        if v['phase'] == 'import':
            if not v['deadline']:
                v['deadline'] = cbor.f64be(min(deadline_limit,
                    time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000))
                self.save()
            deadline = cbor.from_f64be(v['deadline'])
            require(deadline <= deadline_limit, D.PAYLOAD_FORK)
            if not v['pending']:
                request = dict(v=1,kind='ready-import',attempt_id=envelope.open_envelope(v['ready'])['_body']['attempt_id'],
                    ready=v['ready'],receipts=v['receipts'])
                v['pending'] = self.retry(lambda:self.fleet.prepare('DynPublication','Ack',request,deadline=deadline),deadline)
                self.save()
            if not v['reply']:
                def send():
                    reply = self.fleet.send(v['pending'])
                    require(D(reply['status']) in SUCCESS,D(reply['status']))
                    return reply
                v['reply'] = self.retry(send,deadline)
                self.save()
            self.fleet.retire(v['pending'])
            v['phase'] = 'observing'
            self.save()

    def run_ready(self):
        end = time.monotonic()+self.run['timing']['T_ready']/1000
        while True:
            snapshot = self.retry(self.fleet.opening_snapshot,end)
            require(snapshot['run_status'] in ('OPENING','GENESIS','TRAINING'),D.REFUSED_STATE)
            if snapshot['run_status'] == 'OPENING':
                time.sleep(.2)
                continue
            assignment = opening_assignment(snapshot,self.run)
            own = assignment.own(0)
            require(own['state'] == 'ACTIVE',D.REFUSED_STATE)
            holder = own['holder_pid'] == self.fleet.client.context['participant_id']
            if holder:require(own['holder_inc'] == self.fleet.client.context['incarnation'],D.WRONG_INCARNATION)
            if holder and self.value is None:
                cut = self.retry(lambda:self.fleet.client.request('CpuInitialObserve',{}),end)
                relays = self.retry(lambda:self.fleet.client.request('OwnerRelays',{}),end)['relays']
                peers = [row['peer_id'] for row in relays['entries'][:2]]
                require(len(peers) == len(set(peers)) == 2 and cut['head'],D.REFUSED_RECEIPT)
                prepared={}
                if 'cpu_lifecycle' in self.run:
                    from mesh.runtime.fleet_cpu_window import preparation_lifetime
                    remaining=(preparation_lifetime(self.fleet,self.run)-time.time_ns()//1_000_000)/1000
                    staging_end=min(end,time.monotonic()+remaining)
                    # The full physical input is local cache preparation, not
                    # a signed READY attempt. Transfer it before the fresh
                    # target proof and the first immutable mutation budget.
                    # Resumed/unknown operations never enter this edge.
                    with self.owner.backend._lock:
                        require(self.owner.backend.steps==0,D.REFUSED_STATE)
                        prepared['prepared_state']=self.retry(lambda:self.fleet.stage_opening_ready(
                            block=0,geometry=self.owner.geometry,state_reader=self.owner.capture_block,
                            step=0,deadline=staging_end),staging_end)
                # Obtain the first recipient's complete current native input
                # before the initial READY signature or send budget exists.
                # A restored journal never starts this preparation again.
                self.retry(lambda:self.preparation_target(peers[0]),end)
                self.value = dict(run=S.RUN_OBJECTS.encode(self.run),phase='ready',peers=peers,
                    pending=b'',ready=b'',receipts=[],copy_index=0,deadline=cbor.f64be(
                        time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000),reply=b'',**prepared)
                self.save()
            if holder: self.publish()
            result = self.retry(lambda:self.fleet.client.request('CpuOpeningReadyObserve',{}),end)
            if result['ready'] and snapshot['run_status'] == 'TRAINING':
                require(type(snapshot.get('proof')) is bytes and bool(snapshot['proof']), D.REFUSED_RECEIPT,
                    'TRAINING requires the original fully validated F/FAA/READY release proof')
                return dict(ready_digest=ids.sha256(result['ready']),state_digest=result['state_digest'],
                    receipt_digest=result['receipt_digest'],source_head_cid=result['source_head_cid'],
                    release_proof_digest=ids.sha256(snapshot['proof']))
            time.sleep(.2)


def prepare_cpu_ready(fleet,owner,*,state_dir):
    workflow = CpuStep0Ready(fleet,owner,Path(state_dir)/'cpu-opening.sqlite')
    try: return workflow.run_ready()
    finally: workflow.journal.close()
