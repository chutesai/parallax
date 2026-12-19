"""Installed native caller for ORIGINAL committed handoff attempts.

This does not elect/reserve owners or create an attempt. The planner supplies
HANDOFF; the donor supplies actual complete state and two physical copies;
I's original Seal/Activate actors decide. Every mutation retains its original
journaled bytes/deadline, including unknown sends and process reconstruction.
"""
from contextlib import contextmanager
from pathlib import Path
import math
import time

from mesh.control import schema as S, txn as T
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import HEAD_RECORD
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


class NativeTransferControl:
    """Trusted action scope, independently reobserved before/after device work.

    Only owner capture/stop/exact install can use it. The backend safe-point
    lock must span the entire scope so no productive step can see this narrow
    permission. Normal training permission remains held throughout a drain.
    """
    def __init__(self, bootstrap, snapshot, *, deadline):
        require(type(bootstrap) is NativeBootstrap, D.REFUSED_BINDING)
        self.bootstrap, self.fleet, self.inputs = bootstrap, bootstrap.fleet, bootstrap.inputs
        from mesh.runtime.fleet_native_handoff import geometry
        geometry(self.inputs.run_object)
        require(S.binding_of(self.fleet.client.context) == S.binding_of(self.inputs.run_object), D.WRONG_RUN)
        require(type(snapshot) is dict and set(snapshot) == {'own','head','xfer','source_head_cid'}
            and ids.is_cid(snapshot['source_head_cid']), D.REFUSED_BINDING)
        self.own, self.head, self.xfer = (snapshot[n] for n in ('own','head','xfer'))
        from mesh.runtime.owner_assignment import OWN_ROW
        own, head = OWN_ROW.decode(self.own), HEAD_RECORD.decode(self.head)
        x = S.ownership_schema('xfer', self.inputs.run_object).decode(self.xfer)
        self.block, self.state_digest = own['block'], x.get('state_digest')
        require(own['block'] == head['block'] == x['block'] and x['kind'] == 'handoff'
            and own['term'] == x['expected_own_term'] + int(x['status'] == 'DONE')
            and x['rank_count'] == self.inputs.run_object['rank_count'] == 1
            and head['fold_seq'] == x['cut_fold_seq'], D.REFUSED_ATTEMPT)
        subject = self.inputs.participant_id, self.inputs.incarnation
        self.donor = subject == (x['from_pid'], x['from_inc'])
        require(self.donor or subject == (x['to_pid'], x['to_inc']), D.REFUSED_AUTH)
        self.x, self.owner = x, own
        self.end = min(deadline, time.monotonic() +
            (x['deadline_unix_ms'] - time.time_ns() // 1_000_000) / 1000)
        self.budget = ReadBudget(self.end, self.fleet.client.endpoint.cancel)
        self.check()

    def check(self):
        self.budget.check()
        require(time.time_ns() // 1_000_000 < self.x['deadline_unix_ms'], D.REFUSED_DEADLINE)
        current = self.fleet.client.request('NativeHandoffObserve', dict(block=self.block), deadline=self.end)
        require(type(current) is dict and set(current) == {'own','head','xfer','source_head_cid'}
            and ids.is_cid(current['source_head_cid']) and
            (current['own'], current['head'], current['xfer']) == (self.own, self.head, self.xfer),
            D.HEAD_BELOW_FLOOR, 'owner safe point requires its unchanged original transfer cut')
        with self.fleet.client.operation_deadline(self.budget.deadline):
            require(self.inputs.fence_source() is None, D.REFUSED_AUTH)
        require(time.time_ns() // 1_000_000 < self.x['deadline_unix_ms'], D.REFUSED_DEADLINE)
        self.budget.check()

    @contextmanager
    def scope(self, operation):
        require(operation in ('capture','install','stop') and not self.bootstrap._active
                and self.bootstrap._owner_operation is None, D.REFUSED_STATE)
        if self.donor:
            require(operation in ('capture','stop') and self.owner['state'] == 'HANDOFF'
                and self.x['status'] == 'OPEN' and self.x['attempt_active']
                and self.owner.get('xfer_attempt') == self.x['attempt_id']
                and self.x.get('head_digest') == ids.sha256(self.head), D.REFUSED_ATTEMPT)
        else:
            require((self.owner['state'] == 'SEALED' and self.x['status'] == 'OPEN'
                    and self.x['attempt_active'] and self.owner.get('xfer_attempt') == self.x['attempt_id'])
                or (operation == 'capture' and self.owner['state'] == 'ACTIVE'
                    and self.x['status'] == 'DONE' and not self.x['attempt_active']), D.REFUSED_ATTEMPT)
            require(operation != 'stop' and ids.is_cid(self.x.get('manifest_cid')) and
                self.owner.get('retained_manifest_cid') == self.x['manifest_cid'], D.REFUSED_RECEIPT)
        self.check()
        self.bootstrap._owner_operation = self
        try:
            yield
            self.check()
        finally:
            self.bootstrap._owner_operation = None


class NativeHandoffWorkflow:
    def __init__(self, fleet, bootstrap, snapshot, path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.fleet, self.bootstrap, self.run = fleet, bootstrap, bootstrap.inputs.run_object
        self.journal = OwnerRpcJournal(path)
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS native_transfer '
                '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
            old = self.journal.db.execute('SELECT raw FROM native_transfer WHERE id=1').fetchone()
            x = S.ownership_schema('xfer', self.run).decode(snapshot['xfer'])
            if old is None:
                require(x['status'] == 'OPEN' and x['attempt_active'], D.UNKNOWN_COMMIT,
                    'a completed target requires its original physical-install journal')
                NativeTransferControl(bootstrap, snapshot, deadline=time.monotonic() +
                                      self.run['limits']['active_workflow_budget_ms']/1000)
                end = time.monotonic() + min(self.run['limits']['active_workflow_budget_ms']/1000,
                    (x['deadline_unix_ms'] - time.time_ns()//1_000_000)/1000)
                self.value = dict(v=2, run=S.RUN_OBJECTS.encode(self.run), block=x['block'],
                    participant_id=bootstrap.inputs.participant_id, incarnation=bootstrap.inputs.incarnation,
                    attempt=x['attempt_id'], end=cbor.f64be(end), phase='new', index=0,
                    model=b'', manifest=b'', ready=b'', state_digest=b'', peers=[], receipts=[],
                    action=b'', pending=b'', reply={}, deadline=b'', install_source=b'')
                self.save()
            else:
                self.value = cbor.decode(old[0])
                fields = {'v','run','block','participant_id','incarnation','attempt','end','phase','index',
                    'model','manifest','ready','state_digest','peers','receipts','action','pending','reply',
                    'deadline','install_source'}
                # V1 did not record a physical-entry phase or the recipient.
                # Preserve such an ambiguous row; never reinterpret it as new
                # work and repeat the original device installation.
                require(type(self.value) is dict and set(self.value) == fields and
                    type(self.value['v']) is int and self.value['v'] == 2, D.UNKNOWN_COMMIT)
                require(self.value['run'] == S.RUN_OBJECTS.encode(self.run) and
                    (self.value['participant_id'], self.value['incarnation']) ==
                    (bootstrap.inputs.participant_id, bootstrap.inputs.incarnation) and
                    (self.value['block'], self.value['attempt']) == (x['block'], x['attempt_id']), D.PAYLOAD_FORK)
                require(self.value['phase'] in ('new','copying','installing','installed','activating','done') and
                    type(self.value['index']) is int and 0 <= self.value['index'] <= cbor.UINT64_MAX and
                    type(self.value['end']) is bytes and len(self.value['end']) == 8 and
                    math.isfinite(cbor.from_f64be(self.value['end'])) and
                    all(type(self.value[k]) is bytes for k in ('model','manifest','ready','state_digest',
                        'action','deadline','install_source')) and
                    type(self.value['reply']) is dict and type(self.value['peers']) is list and
                    type(self.value['receipts']) is list, D.UNKNOWN_COMMIT)
                pending = self.value['pending']
                action_end = self.value['deadline']
                require(not action_end or len(action_end) == 8 and math.isfinite(cbor.from_f64be(action_end)) and
                    cbor.from_f64be(action_end) <= cbor.from_f64be(self.value['end']), D.UNKNOWN_COMMIT)
                require(pending == b'' or type(pending) is dict and set(pending) == {'handle','deadline'} and
                    type(pending['handle']) is bytes and len(pending['handle']) == 32 and
                    type(pending['deadline']) is bytes and len(pending['deadline']) == 8 and
                    math.isfinite(cbor.from_f64be(pending['deadline'])) and action_end and
                    cbor.from_f64be(pending['deadline']) <= cbor.from_f64be(action_end),
                    D.UNKNOWN_COMMIT)
                if self.value['phase'] == 'new':
                    # An original transport action may be pending before a
                    # physical operation exists. Its separately retained
                    # handle/deadline cannot masquerade as physical entry.
                    require(all(not self.value[k] for k in ('model','manifest','ready','state_digest',
                        'install_source')) and
                        self.value['index'] == 0, D.UNKNOWN_COMMIT)
                if self.value['phase'] in ('installing', 'installed', 'activating'):
                    require(self.value['model'] and len(self.value['state_digest']) == 32 and
                        self.value['install_source'] and not self.value['manifest'] and
                        (bootstrap.inputs.participant_id, bootstrap.inputs.incarnation) ==
                        (x['to_pid'], x['to_inc']) and
                        bool(self.value['ready']) == (self.value['phase'] != 'installing'), D.UNKNOWN_COMMIT)
                if self.value['phase'] in ('installing', 'installed'):
                    require(not any(self.value[k] for k in ('peers','receipts','action','pending','reply','deadline'))
                        and self.value['index'] == 0, D.UNKNOWN_COMMIT)
                if self.value['install_source']:
                    source = cbor.decode(self.value['install_source'])
                    require(type(source) is dict and set(source) == {'own','head','xfer'} and
                        all(type(v) is bytes and v for v in source.values()), D.UNKNOWN_COMMIT)
        except BaseException:
            self.journal.close()
            raise

    def save(self):
        self.journal.db.execute('INSERT OR REPLACE INTO native_transfer VALUES (1,?)', (cbor.encode(self.value),))

    def close(self):
        self.journal.close()

    @property
    def end(self):
        return cbor.from_f64be(self.value['end'])

    def query(self, op, body):
        ReadBudget(self.end, self.fleet.client.endpoint.cancel).check()
        return self.fleet.client.request(op, body, deadline=min(self.end,
            time.monotonic() + self.run['limits']['rpc_query_deadline_ms']/1000))

    def stage(self, state, head):
        value = HEAD_RECORD.decode(head)
        model, pages = P.prepare(state.to_bytes(), run_object=self.run, block=state.block,
                                 term=value['term'], fold_seq=value['fold_seq'])
        for cid, raw in pages.items():
            require(self.query('StatePageStage', dict(raw=raw)) == dict(cid=cid), D.REFUSED_DIGEST)
        return model

    def peers(self):
        from mesh.runtime.fleet_native_initial_publish import publication_peers
        relays = self.query('OwnerRelays', {})['relays']
        peers = publication_peers(relays)[:2]
        # Each recipient's original physical/live source proof precedes ANY
        # newly funded action. These reads do not authorize a send themselves.
        for peer in peers:self.query('OwnerRelays', dict(peer_id=peer))
        return peers

    def action(self, kind, body, peer=None):
        v = self.value
        original = cbor.encode(dict(kind=kind,body=body,peer='' if peer is None else peer))
        require(not v['action'] or v['action'] == original, D.PAYLOAD_FORK)
        if not v['deadline']:
            self.query('NativeHandoffObserve', dict(block=v['block']))
            if peer is not None:self.query('OwnerRelays', dict(peer_id=peer))
            v.update(action=original,deadline=cbor.f64be(min(self.end,
                time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000)))
            self.save()
        deadline = cbor.from_f64be(v['deadline'])
        ReadBudget(deadline, self.fleet.client.endpoint.cancel).check()
        if not v['pending']:
            v['pending'] = (self.fleet.prepare_upload_pages(body['cids'],deadline=deadline)
                if kind == 'upload' else self.fleet.prepare('DynPublication','Ack',body,deadline=deadline))
            self.save()
        if not v['reply']:
            reply = self.fleet.send(v['pending'],peer_id=peer)
            require(D(reply['status']) in SUCCESS, D(reply['status']))
            v['reply'] = reply
            self.save()
        if kind == 'ack':
            r = envelope.verify('durability-receipt',v['reply']['body'],ids.pubkey_from_peer_id(peer)).body
            raw = body.get('manifest',body.get('ready'))
            require(r['replica'] == peer and r['attempt_id'] == v['attempt'] and r['fsync'] and
                    r['bytes_cid'] == ids.cid(raw) and r['readback_digest'] == ids.sha256(raw), D.REFUSED_RECEIPT)
            if v['reply']['body'] not in v['receipts']:v['receipts'].append(v['reply']['body']);self.save()
        self.fleet.retire(v['pending'])
        v.update(index=v['index']+1,action=b'',pending=b'',reply={},deadline=b'')
        self.save()

    def effect(self, kind, raw, receipts, term):
        v = self.value
        return dict(v=1,binding=S.binding_of(self.run),kind=kind,attempt_id=v['attempt'],
            expected_own_term=term,q=T.q_key('handoff',v['block'],v['attempt'],kind),
            payload=dict(block=v['block'],participant_id=self.bootstrap.inputs.participant_id,
                incarnation=self.bootstrap.inputs.incarnation,envelope=raw,receipt_set=receipts))

    def turn(self, execution):
        if self.value['phase'] == 'done':return False
        with ReadBudget(self.end, self.fleet.client.endpoint.cancel).locked(self.journal.lock):
            return self._turn(execution)

    def _turn(self, execution):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        v = self.value
        if v['phase'] == 'done':return False
        snapshot = self.query('NativeHandoffObserve',dict(block=v['block']))
        control = NativeTransferControl(self.bootstrap,snapshot,deadline=self.end)
        x, own = control.x, control.owner
        require(x['attempt_id'] == v['attempt'], D.REFUSED_ATTEMPT)
        if x['status'] == 'DONE':
            require(not x['attempt_active'] and own['state'] == 'ACTIVE'
                and (own['holder_pid'],own['holder_inc']) == (x['to_pid'],x['to_inc'])
                and own['term'] == x['expected_own_term']+1
                and own.get('retained_manifest_cid') == x['manifest_cid'], D.REFUSED_TERM)
            if not control.donor:
                actual = execution.owner_transfer(control,'capture')
                require(actual.state_digest == x['state_digest'], D.REFUSED_DIGEST)
            require(v['state_digest'] == x['state_digest'], D.REFUSED_DIGEST)
            v.update(phase='done');self.save()
            return True
        require(x['status'] == 'OPEN' and x['attempt_active'], D.REFUSED_ATTEMPT)
        if control.donor:
            if own['state'] == 'SEALED':return True
            require(own['state'] == 'HANDOFF', D.REFUSED_STATE)
            if v['phase'] == 'new':
                actual = execution.owner_transfer(control,'stop')
                model = self.stage(actual,control.head)
                prepared = self.query('NativeHandoffDonor',dict(block=v['block'],model=model))
                require(prepared['state_digest'] == actual.state_digest and
                    prepared['rank_digests'] == list(actual.rank_digests()) and
                    prepared['head_digest'] == ids.sha256(control.head), D.REFUSED_DIGEST)
                v.update(model=model,manifest=prepared['manifest'],state_digest=actual.state_digest,
                         peers=self.peers(),phase='copying');self.save()
            doc = P.descriptor_schema(self.run).decode(v['model'])
            _, pages = P.read(doc,lambda cid:self.query('StatePageRead',dict(cid=cid))['raw'],
                run_object=self.run,deadline=self.end,cancel=self.fleet.client.endpoint.cancel)
            count = 8*S.BULK_BYTES//(P.policy(self.run)['page_bytes']+4096)
            cids = list(pages)
            batches = [cids[i:i+count] for i in range(0,len(cids),count)]
            n = len(batches)*2
            if v['index'] < n:
                i=v['index'];self.action('upload',dict(cids=batches[i//2]),v['peers'][i%2])
            elif v['index'] < n+2:
                self.action('ack',dict(kind='manifest',attempt_id=v['attempt'],manifest=v['manifest']),v['peers'][v['index']-n])
            elif v['index'] == n+2:
                receipts=E.RECEIPT_SET.encode(E.manifest_receipt_set(self.run,v['attempt'],v['receipts']))
                self.action('seal',self.effect('seal',v['manifest'],receipts,own['term']))
        elif own['state'] == 'SEALED':
            if v['phase'] in ('new', 'installing', 'installed'):
                from mesh.runtime.fleet_native_transfer_install import install
                install(self, execution, control)
                peers = self.peers()
                control.check()
                v.update(peers=peers, phase='activating');self.save()
            if v['index'] < 2:
                self.action('ack',dict(v=1,kind='ready',attempt_id=v['attempt'],ready=v['ready']),v['peers'][v['index']])
            elif v['index'] == 2:
                receipts=E.RECEIPT_SET.encode(E.ready_receipt_set(self.run,v['attempt'],v['receipts']))
                self.action('activate',self.effect('activate',v['ready'],receipts,own['term']))
        return True


class NativeHandoffService:
    def __init__(self, fleet, bootstrap, state_path):
        self.fleet, self.bootstrap = fleet, bootstrap
        self.root = Path(state_path).parent/'native-transfers'
        self.workflows = {}

    def __call__(self, execution):
        work = None
        for attempt in range(10):
            try:
                work = self.fleet.client.request('NativeHandoffWork', {})
                break
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE) or attempt >= 9:
                    raise
                if self.fleet.client.endpoint.cancel.wait(0.2):
                    raise DynError(D.REVOKED) from None
        require(type(work) is dict and set(work)=={'attempts','source_head_cid'} and
                type(work['attempts']) is list and len(work['attempts'])<=128 and
                ids.is_cid(work['source_head_cid']),D.REFUSED_BINDING)
        for snapshot in work['attempts']:
            x=S.ownership_schema('xfer',self.bootstrap.inputs.run_object).decode(snapshot['xfer'])
            key=x['block'],x['attempt_id']
            if key not in self.workflows:
                self.root.mkdir(parents=True,exist_ok=True)
                self.workflows[key]=NativeHandoffWorkflow(self.fleet,self.bootstrap,snapshot,
                    self.root/f'{key[0]}-{key[1]}.sqlite')
        consumed=changed=False
        for workflow in self.workflows.values():
            before=(workflow.value['phase'],workflow.value['index'])
            consumed=workflow.turn(execution) or consumed
            changed=changed or before!=(workflow.value['phase'],workflow.value['index'])
        if consumed and not changed:
            # Match the CPU caller's bounded observation pacing. This wait
            # counts against the unchanged attempt/RPC budgets; it cannot
            # pause, renew or extend either original deadline.
            self.fleet.client.endpoint.cancel.wait(.05)
        return consumed

    def close(self):
        for workflow in self.workflows.values():workflow.close()
        self.workflows.clear()
