"""Publish the owner's measured native proposal through the original two-copy E journal."""
from pathlib import Path
import time

from mesh.control import schema as S
from mesh.control.native_state_policy import GROUP_PAGES
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_replica_publication import ReplicatedPublication
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D, SUCCESS


class NativeTrainedPublication(ReplicatedPublication):
    def __init__(self, fleet, path):
        self.fleet, self.run = fleet, fleet.run
        self.journal = OwnerRpcJournal(Path(path).with_suffix('.native-trained.sqlite'))
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial (id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            row = self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value = None if row is None else cbor.decode(row[0])
            if row is not None:
                require(self.value['run'] == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
        except BaseException:
            self.journal.close()
            raise

    def _budget(self):
        v = self.value
        require(time.time_ns()//1_000_000 < v['expiry_unix_ms'], D.REFUSED_DEADLINE)
        budget = ReadBudget(cbor.from_f64be(v['end']), self.fleet.client.endpoint.cancel)
        budget.check()
        return budget

    def _begin(self, work):
        end = time.monotonic()+(work['expiry_unix_ms']-time.time_ns()//1_000_000)/1000
        budget = ReadBudget(end,self.fleet.client.endpoint.cancel)
        budget.check()
        query = work['request']
        block = query['block']
        if self.value is None:
            # Store the original deadline before entering the owner safe point.
            self.value = dict(v=2,run=S.RUN_OBJECTS.encode(self.run),block=block,packet=query['packet'],
                              job_cid=ids.cid(query['original']['job']),parent=work['parent'],
                              expiry_unix_ms=work['expiry_unix_ms'],end=cbor.f64be(end),model=b'',
                              frame=b'',head=b'',q='',index=0,pending=b'',reply=b'',deadline=b'',
                              receipts=[],peers=[])
            self.save()
        v = self.value
        require((v['block'],v['packet'],v['job_cid'],v['parent'],v['expiry_unix_ms']) ==
                (block,query['packet'],ids.cid(query['original']['job']),work['parent'],work['expiry_unix_ms']),
                D.PAYLOAD_FORK)
        return self._budget()

    def stage(self, execution, work):
        from mesh.runtime.native_trained_fold import prepare
        budget = self._begin(work)
        if self.value['model']:
            return
        fold = prepare(self.fleet, execution, block=self.value['block'],
                       sequence=work['sequence'], deadline=budget.deadline)
        self._stage_candidate(work, fold)

    def _stage_candidate(self, work, fold):
        from mesh.control.native_fold_round import coordinates
        from mesh.runtime.native_trained_fold import NativeTrainedFold
        budget = self._budget()
        v = self.value
        block = v['block']
        require(type(fold) is NativeTrainedFold and fold.run_bytes == v['run']
                and fold.head == v['parent'] == work['parent']
                and fold.packet == v['packet'] == work['request']['packet']
                and fold.numerical.source.block == block == work['request']['block'], D.REFUSED_PREDECESSOR)
        state = fold.captured_publication_state()
        step, _ = coordinates(self.run,parent=fold.head,aggregation=fold.aggregation,packet=fold.packet,
                              source_step=self.run['native_fold_round']['first_source_step'])
        model, objects = P.prepare(state.to_bytes(),run_object=self.run,block=block,term=1,fold_seq=2)
        from mesh.runtime.fleet_native_pages import stage_fold_pages
        stage_fold_pages(self.fleet, model, objects, budget)
        relays = self.fleet.client.request('OwnerRelays',{},deadline=budget.deadline)['relays']
        from mesh.runtime.fleet_native_initial_publish import publication_peers
        peers = publication_peers(relays)
        v.update(model=model,sequence=work['sequence'],boundary=step,peers=peers,relays=relays)
        budget.check()
        self.save()

    def _read(self, cid):
        raw = self.fleet.client.request('StatePageRead',dict(cid=cid),deadline=self._budget().deadline)['raw']
        require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    def _operation_deadline(self, budget):
        client = self.fleet.client
        span = min(self.run['limits']['rpc_submit_deadline_ms']/1000,
                   client.timeout, client.query_budget, client.submit_budget)
        return min(budget.deadline, time.monotonic()+span)

    def _recipients(self, peers, offset):
        # Scalar journals may already own an original per-recipient signature.
        version = self.value.get('v', 1)
        require(type(version) is int and version in (1, 2), D.REFUSED_STATE)
        if version == 1:
            return peers[offset]
        require(offset % 3 == 0, D.PAYLOAD_FORK)
        return tuple(peers[offset:offset+3])

    def advance(self, work):
        from mesh.runtime.fleet_cpu_frame import frame_for_rank
        v = self.value
        budget = self._budget()
        doc = P.describe(v['model'],run_object=self.run,block=v['block'],term=1,fold_seq=2)
        require(doc['v'] == 5 and (doc['block'],doc['term'],doc['fold_seq']) == (v['block'],1,2), D.REFUSED_BINDING)
        # Index and data pages are both original objects. Upload one bounded
        # batch per action, keeping only that batch in rank memory on recovery.
        page_bytes = self.run['state_paging']['page_bytes']
        count = (doc['byte_length']+page_bytes-1)//page_bytes
        groups = doc['page_cids']
        batch = 8*S.BULK_BYTES//(self.run['state_paging']['page_bytes']+4096)
        require(batch > 0 and len(groups) == (count+GROUP_PAGES-1)//GROUP_PAGES, D.REFUSED_BINDING)
        n = len(v['peers'])
        batches = (count+len(groups)+batch-1)//batch
        i = v['index']
        if i < batches*n:
            offset, peer = divmod(i,n)
            first, last = offset*batch, min((offset+1)*batch,count+len(groups))
            parts = []
            while first < min(last,count):
                group, within = divmod(first,GROUP_PAGES)
                index = P.page_schema(self.run).decode(self._read(groups[group]))
                require(index['kind'] == 'index' and index['index'] == group and
                        all(index[k] == doc[k] for k in (*S.binding_of(self.run),'state_cid','block','term','fold_seq'))
                        and len(index['data_cids']) == min(GROUP_PAGES,count-group*GROUP_PAGES), D.REFUSED_BINDING)
                take = min(len(index['data_cids'])-within,last-first)
                parts.extend(self._read(cid) for cid in index['data_cids'][within:within+take])
                first += take
            parts.extend(self._read(cid) for cid in groups[max(first-count,0):max(last-count,0)])
            body = dict(kind='block-state-pages',pages=parts)
            require(parts and len(cbor.encode(body)) <= 8*S.BULK_BYTES, D.REFUSED_LIMIT)
            self._publish_action(('upload', body, self._recipients(v['peers'], peer)))
            return True

        if not work['proof']:
            return False
        require(work['proof'] == v['model'], D.REFUSED_DIGEST)
        if not v['frame']:
            if 'frame_deadline' not in v:
                v['frame_deadline'] = cbor.f64be(self._operation_deadline(budget))
                self.save()
            vector = [dict(stream_id=self.fleet.client.context['participant_id'],seq=v['sequence'])]
            signed = frame_for_rank(self.fleet,dict(block=v['block'],model=v['model'],contribution_ids=vector,
                consumed_vector=vector,boundary=v['boundary'],chunk=0),deadline=cbor.from_f64be(v['frame_deadline']),
                strict_deadline=True)
            v.update(q=signed['q'],head=signed['head'],frame=signed['frame'])
            self.save()
        i -= batches*n
        if i < n:
            action = 'upload',dict(kind='evl-frame',frame=v['frame']),self._recipients(v['peers'], i)
        elif i < n+2:
            action = 'ack', dict(kind='fold',q=v['q'],heads=[v['head']]),self._recipients(v['peers'][:2], i-n)
        elif i == n+2:
            action = 'import', dict(kind='fold-import',q=v['q'],heads=[self._head()],receipts=v['receipts']),None
        elif i == n+3:
            action = 'publish', dict(q=v['q'],heads=[self._head()],boundary=v['boundary'],chunk=0),None
        else:
            require(i == n+4, D.REFUSED_STATE)
            return False
        self._publish_action(action)
        return True

    def reconcile(self, work):
        """Consume the authenticated E receipt after a lost final rank reply."""
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        from mesh.runtime.native_trained_history import publication_receipt
        v = self.value
        if v is None or v.get('done'):
            return
        require(v['frame'] and len(v['receipts']) == 2, D.UNKNOWN_COMMIT)
        head = self._head()
        require(HEAD.encode(head) == work['head'] and v['q'] == work['stamp']['q'], D.UNKNOWN_COMMIT)
        publication_receipt(self.run, v['block'], head, work['stamp'], work['receipt'])
        if v['pending']:
            # The supervisor requires its original known success before it
            # will retire this handle. An unknown send stays in both journals.
            operation = dict(q=v['q'], heads=[head], boundary=v['boundary'], chunk=0)
            consumed = ids.cid(cbor.encode([v['pending'], operation, work['receipt']]))
            matches = [row for row in self.fleet.pending() if row['handle'] == v['pending']['handle']]
            if matches:
                row, = matches
                require((row['service'], row['method'], row['raw'], row['deadline']) ==
                        ('DynPublication', 'PublishState', cbor.encode(operation), v['deadline']), D.PAYLOAD_FORK)
                require(v.get('consumed', consumed) == consumed, D.PAYLOAD_FORK)
                v['consumed'] = consumed
                self.save()
                self.fleet.retire(v['pending'])
            elif v.get('consumed') != consumed:
                require(v['reply'] and D(v['reply']['status']) in SUCCESS, D.UNKNOWN_COMMIT)
                self.consume_reply('publish', operation, v['reply'])
        v.update(done=True, pending=b'', deadline=b'', reply=b'')
        self.save()

    def _prepare_page_upload(self, pages, deadline):
        # advance read these exact bytes from this supervisor. Preparation
        # re-reads and hashes its durable copies before signing the Put.
        return self.fleet.prepare_upload_pages([ids.cid(raw) for raw in pages], deadline=deadline)

    def _prepare_pending(self, action):
        kind, _, peer = action
        budget = self._budget()
        if not self.value['deadline']:
            if type(peer) is tuple:
                targets = self.fleet.client.request('OwnerRelays', dict(peer_ids=list(peer), exact=True),
                                                    deadline=budget.deadline)
                require([row['peer_id'] for row in targets['relays']] == list(peer), D.NOT_IN_RELAY_SET)
            elif peer is not None:
                relay = self.fleet.client.request('OwnerRelays',dict(peer_id=peer),deadline=budget.deadline)
                require(relay['relay']['peer_id'] == peer,D.NOT_IN_RELAY_SET)
            # The same deadline goes through a rank query to prepare and a
            # mutation to send. Persist their common bound before signing so
            # a second prepare can recover the byte-identical original handle.
            self.value['deadline'] = cbor.f64be(self._operation_deadline(budget))
            self.save()
        require(cbor.from_f64be(self.value['deadline']) <= budget.deadline,D.PAYLOAD_FORK)
        return super()._prepare_pending(action)

    def consume_reply(self, kind, body, reply):
        if kind == 'publish':
            answer = cbor.decode(reply['body'])
            require(type(answer) is dict and set(answer) == {'revision'} and
                    type(answer['revision']) is int and answer['revision'] > 0, D.REFUSED_RECEIPT)
        if kind == 'upload':
            if body['kind'] == 'block-state-pages':
                cids = [ids.cid(raw) for raw in body['pages']]
                expected = dict(cid=cids[0]) if len(cids) == 1 else dict(cids=cids)
            else:
                expected = dict(cid=ids.cid(body['frame']))
            require(reply['body'] == cbor.encode(expected), D.REFUSED_DIGEST)


OPERATION = 'NativeFoldOwnerWork'


def request(fleet, body, *, deadline, cancel):
    from mesh.control import native_replay_job as J
    from mesh.control.services.native_initial_ownership import NativeInitialization
    from mesh.runtime import native_fold_packet as packet, native_trained_w6 as w6
    from mesh.runtime.fleet_native_initial_publish import CutRecords
    from mesh.wire import envelope
    require(body == {} and fleet.learner.run_object.get('native_initialization',{}).get('v') == 3
            and 'native_fold_round' in fleet.learner.run_object and fleet.journal.same_boot,D.REFUSED_POLICY)
    budget = ReadBudget(deadline,cancel)
    learner = fleet.learner
    learner._check()
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    require(cut._run == learner.run_object,D.WRONG_RUN)
    cut._participant_fences()
    owners = [e for e in cut._run['native_initialization']['owners'] if
              (e['participant_id'],e['incarnation']) == (learner.pid,learner.inc)]
    require(len(owners) == 1,D.REFUSED_ROLE)
    block = owners[0]['block']
    rows = CutRecords(cut,block)
    pk = S.rest(packet.KIND,block,1,2)
    work = {}
    if rows.get(pk) is not None:
        initial = NativeInitialization.from_cut(fleet,cut)
        combined = [dict(domain=d,partition=p,k=k,row=v) for (d,p,k),v in cut._rows.items()]
        query = packet.validate_source(dict(domain='ownership',partition=cut._home(block),k=pk,row=rows.get(pk).value),
                                       cut._run,combined)
        head = cut.head(block)
        member = cut.current_participant(learner.pid).value
        job = J.job(envelope.verify(J.JOB,query['original']['job'],member['node_pubkey']).body,cut._run)
        require((job['participant_id'],job['incarnation'],member['node_pubkey']) ==
                (learner.pid,learner.inc,learner.identity.node_pubkey),D.REFUSED_AUTH)
        if head.value['fold_seq'] == 1:
            require(head.value['term'] == 1 and ids.cid(head.raw) == cbor.decode(rows.get(pk).value)['parent_cid']
                    and cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_PREDECESSOR)
            own = cut.ownership(block).value
            require((own['holder_pid'],own['holder_inc'],own['term'],own['state']) == (learner.pid,learner.inc,1,'ACTIVE'),
                    D.REFUSED_TERM)
            mk, rk = w6.keys(initial,block)[-2:]
            model = b''
            if rows.get(rk) is not None:
                signed = rows.get(w6.rows(initial,block).proof)
                require(signed is not None and rows.get(mk) is not None,D.REFUSED_RECEIPT)
                model = rows.get(mk).value
                w6.receipt(initial,rows,block,model,signed.value)
            require(time.time_ns()//1_000_000 < job['expiry_unix_ms'],D.REFUSED_DEADLINE)
            work = dict(request=query,parent=head.raw,sequence=job['sequence'],expiry_unix_ms=job['expiry_unix_ms'],
                        proof=model)
        else:
            from mesh.runtime import native_trained_history as history
            from mesh.runtime.native_first_proof import PUBLICATION_TIME
            stamp = rows.decoded(history.time_key(block), PUBLICATION_TIME)
            receipt = rows.decoded(history.receipt_key(block), S.OPERATION_RECEIPT)
            require(stamp is not None and receipt is not None, D.REFUSED_RECEIPT)
            history.publication_receipt(cut._run, block, head.value, stamp, receipt)
            work = dict(head=head.raw, stamp=stamp, receipt=receipt)
    cut._participant_fences()
    cut._check_current()
    learner._check()
    budget.check()
    return dict(work=work)


def poll(fleet, execution, path):
    work = fleet.client.request(OPERATION,{})['work']
    if not work:
        return False
    publication = NativeTrainedPublication(fleet,path)
    try:
        if 'head' in work:
            publication.reconcile(work)
            return False
        publication.stage(execution,work)
        publication.advance(work)
        # Preserve the measured numerical boundary until the accepted E2 is installed.
        return True
    finally:
        publication.close()
