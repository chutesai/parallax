"""Installed initial checkpoint publication through the CPU host's E workflow."""
from pathlib import Path
from types import SimpleNamespace
import time

from mesh.control import schema as S
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.fleet_replica_publication import ReplicatedPublication
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

PROGRESS_LOG_INTERVAL_S = 15.0


def publication_peers(relays):
    """Upload to every relay and request the first two ACKs from distinct domains."""
    entries = relays['entries']
    peers = [entry['peer_id'] for entry in entries]
    require(2 <= len(peers) <= 7 and len(set(peers)) == len(peers), D.REFUSED_RECEIPT)
    second = next((i for i, entry in enumerate(entries) if
                   entry['failure_domain'] != entries[0]['failure_domain']), None)
    require(second is not None, D.REFUSED_RECEIPT)
    return [peers[0], peers[second], *peers[1:second], *peers[second+1:]]


class CutRecords:
    """Read-only adapter; every value comes from this complete accepted cut."""
    def __init__(self, cut, block):
        self.cut, self.home = cut, cut._home(block)

    def get(self, key):
        self.cut._check_current()
        self.cut._source('ownership',self.home)
        raw = self.cut._rows.get(('ownership',self.home,key))
        return None if raw is None else SimpleNamespace(value=raw)

    def decoded(self, key, schema):
        value = self.get(key)
        if value is None:return None
        return schema.decode(self.cut.record('ownership',key,schema,partition=self.home).raw)


def initial_source(fleet, cut):
    """Initial assignment before any E head, without the opening/head cycle."""
    from mesh.control.services.native_initial_ownership import ORIGIN
    from mesh.runtime.fleet_native_recompute_source import assignment_for
    initial = NativeInitialization.from_cut(fleet,cut)
    held = [b for b,e in initial.owners.items() if (e['participant_id'],e['incarnation']) ==
        (fleet.learner.pid,fleet.learner.inc)]
    if not held and S.legacy_trunk_home_enabled(cut._run) and fleet.learner.inc > 1 and cut.policy().value['run_status'] == 'TRAINING':
        held = [b for b,e in initial.owners.items() if (e['participant_id'],e['incarnation']) ==
            (fleet.learner.pid,1)]
    require(len(held) == 1,D.REFUSED_CAPACITY)
    block = held[0]
    if cut.policy().value['run_status'] == 'OPENING':
        records = CutRecords(cut, block)
        if records.get(ORIGIN) is None or records.get(initial.source_key(block)) is None:
            raise DynError(D.RETRY_UNAVAILABLE, 'waiting for initial native owner assignment')
        for b in range(cut._run['geometry']['B']):
            if cut.ownership_optional(b) is None:
                raise DynError(D.RETRY_UNAVAILABLE, 'waiting for all initial native ownership rows')
        cut._source('members', '0')
        for entry in initial.owners.values():
            if ('members', '0', 'part/' + entry['participant_id']) not in cut._rows:
                raise DynError(D.RETRY_UNAVAILABLE, 'waiting for all initial native owner memberships')
    source = initial.check_source(CutRecords(cut,block),block)
    assignment = assignment_for(cut)
    for b, entry in initial.owners.items():
        own = assignment.own(b)
        require((own['holder_pid'], own['holder_inc'], own['term'], own['state']) ==
            (entry['participant_id'],entry['incarnation'],1,'ACTIVE'),D.REFUSED_TERM)
    head = cut.head_optional(block)
    if head is not None:
        require((head.value['term'],head.value['fold_seq']) == (1,1),D.REFUSED_PREDECESSOR)
    return source,assignment,head


def prepare_frame(fleet, body, *, deadline, cancel):
    """Full physical capture equals the original checkpoint BEFORE signing."""
    if 'native_fold_round' in fleet.learner.run_object and body.get('contribution_ids'):
        from mesh.runtime.fleet_native_trained_frame import prepare as trained
        return trained(fleet, body, deadline=deadline, cancel=cancel)
    from mesh.runtime.fleet_native_initial import reference, reference_component_digests
    from mesh.runtime.fleet_native_pages import (
        OFF_GIL_STATE_THRESHOLD_BYTES,
        read_verified_state,
        state,
        verify_local_state_off_gil,
    )
    from mesh.runtime.fleet_cpu_frame import prepare
    from mesh.runtime.committed_reads import ReadBudget
    import gc as _gc
    budget=ReadBudget(deadline,cancel)
    budget.check()
    require(type(body) is dict and set(body) ==
        {'block','model','contribution_ids','consumed_vector','boundary','chunk'}
        and body['contribution_ids'] == body['consumed_vector'] == []
        and body['boundary'] == body['chunk'] == 0,D.REFUSED_BINDING)
    fleet.learner._check()
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    initial=NativeInitialization.from_cut(fleet,cut)
    block=body['block']
    require(type(block) is int and block in initial.owners and
        (initial.owners[block]['participant_id'],initial.owners[block]['incarnation']) ==
            (fleet.learner.pid,fleet.learner.inc),D.REFUSED_TERM)
    source=initial.check_source(CutRecords(cut,block),block)
    require(time.time_ns()//1_000_000 < source['assigned_unix_ms']+cut._run['timing']['T_ready'],D.REFUSED_DEADLINE)
    paging_v = P.policy(cut._run)['v']
    if paging_v == 4:
        doc = S.BLOCK_STATE_PAGES_V5.decode(body['model'])
        require(doc['block'] == block, D.REFUSED_BINDING)
        journal_path = getattr(getattr(fleet, 'journal', None), 'path', None)
        if doc['byte_length'] >= OFF_GIL_STATE_THRESHOLD_BYTES and journal_path:
            local_info = verify_local_state_off_gil(
                cut._run, journal_path, doc, deadline=deadline, cancel=cancel,
            )
            actual_block = local_info['block']
            actual_state_digest = local_info['state_digest']
            actual_comp_digests = list(local_info['component_digests'])
        else:
            local_pages = fleet.state_pages
            actual = read_verified_state(
                doc,
                lambda cid: local_pages.read(cid, deadline=deadline, cancel=cancel),
                run_object=cut._run,
                deadline=deadline,
                cancel=cancel,
            )
            actual_block = actual.block
            actual_state_digest = actual.state_digest
            actual_comp_digests = [ids.sha256(c) for c in actual.components]
            del actual
            _gc.collect()
    else:
        raw=fleet.state_pages.assemble(body['model'],block=block,deadline=deadline,cancel=cancel)
        actual=state(raw,cut._run,block)
        del raw
        actual_block = actual.block
        actual_state_digest = actual.state_digest
        actual_comp_digests = [ids.sha256(c) for c in actual.components]
        del actual
        _gc.collect()
    # Re-acquire fresh accepted cuts if the control head legitimately advances
    # while assembling or reading multi-GiB immutable step-0 checkpoint blobs.
    def _fresh_blob(cid):
        nonlocal cut
        for attempt in range(20):
            budget.check()
            try:
                return cut.blob(cid)
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or attempt >= 19:
                    raise
                cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
                cut._participant_fences()
        raise DynError(D.HEAD_BELOW_FLOOR, 'accepted cut changed')

    root = None
    for attempt in range(10):
        budget.check()
        try:
            cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
            initial = NativeInitialization.from_cut(fleet, cut)
            root, _ = initial.checkpoint(block)
            break
        except DynError as exc:
            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or attempt >= 9:
                raise
    exp_state_digest, exp_comp_digests = reference_component_digests(cut._run, root, _fresh_blob, block)
    require(
        actual_block == block
        and actual_state_digest == exp_state_digest
        and actual_comp_digests == exp_comp_digests,
        D.REFUSED_DIGEST,
        'native initial physical capture differs from its original signed checkpoint',
    )
    # Re-verify ownership, source, T_ready, and fences on a current cut before signing.
    cut=fleet.reads.cut(deadline=deadline,cancel=cancel)
    initial=NativeInitialization.from_cut(fleet,cut)
    require(type(block) is int and block in initial.owners and
        (initial.owners[block]['participant_id'],initial.owners[block]['incarnation']) ==
            (fleet.learner.pid,fleet.learner.inc),D.REFUSED_TERM)
    source=initial.check_source(CutRecords(cut,block),block)
    require(time.time_ns()//1_000_000 < source['assigned_unix_ms']+cut._run['timing']['T_ready'],D.REFUSED_DEADLINE)
    # The original durable frame journal refuses a changed deadline/body or
    # unknown signing outcome. It never reconstructs a lost signature.
    cut._participant_fences();cut._check_current();budget.check()
    return prepare(fleet,body,deadline=deadline,cancel=cancel)


class NativeInitialPublication(ReplicatedPublication):
    """Same per-action journal, original handles, r=2 import and E publication."""
    layout='native-initial-pages-v1'

    def __init__(self, bootstrap, backend):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        self.bootstrap,self.backend=bootstrap,backend
        self.fleet,self.run=bootstrap.fleet,bootstrap.inputs.run_object
        self.block=bootstrap.snapshot['block']
        self._staged_cids: set[bytes] = set()
        self._pub_t0: float | None = None
        self._pub_last_log: float | None = None
        self._pub_upload_bytes: int = 0
        self._pub_upload_actions: int = 0
        self.journal=OwnerRpcJournal(
            Path(bootstrap.state_path).with_suffix('.native-initial.sqlite'),
            concurrent_readers=True,
        )
        try:
            require(self.journal.same_boot,D.UNKNOWN_COMMIT)
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS cpu_initial '
                '(id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)')
            old=self.journal.db.execute('SELECT raw FROM cpu_initial WHERE id=1').fetchone()
            self.value=None if old is None else cbor.decode(old[0])
            import gc as _gc
            first=backend.capture_initial_block(self.block)
            if callable(getattr(backend, 'capture_initial_block_digests', None)):
                from mesh.runtime.fleet_native_owner import SparkBlockOwner
                first_digests = SparkBlockOwner._component_digests_of(first)
                second_digests = backend.capture_initial_block_digests(self.block)
                require(second_digests == first_digests, D.REFUSED_DIGEST)
            else:
                second=backend.capture_initial_block(self.block)
                require(second.block == first.block and second.components == first.components,D.REFUSED_DIGEST)
                del second
            if P.policy(self.run)['v'] == 4:
                from mesh.runtime.committed_reads import ReadBudget
                from mesh.runtime.fleet_native_pages import (
                    prepare_descriptor_from_state,
                    stage_state_pages,
                )
                cancel = getattr(getattr(self.fleet.client, 'endpoint', None), 'cancel', None)
                if callable(getattr(getattr(self.fleet, 'client', None), 'request', None)):
                    self.model, self._page_cids, self._page_sizes = stage_state_pages(
                        self.fleet, first, block=self.block, term=1, fold_seq=1,
                        budget=ReadBudget(self.bootstrap._end, cancel),
                        return_inventory=True,
                        run_object=self.run,
                    )
                    self._staged_cids.update(self._page_cids)
                else:
                    self.model, self._page_cids, self._page_sizes = prepare_descriptor_from_state(
                        first, run_object=self.run, block=self.block, term=1, fold_seq=1,
                        return_inventory=True,
                    )
                self.pages = None
            else:
                first_bytes=first.to_bytes()
                self.model,self.pages=P.prepare(
                    first_bytes,run_object=self.run,block=self.block,term=1,fold_seq=1,verified_state=first,
                )
                self._page_cids = list(self.pages.keys())
                self._page_sizes = {c: len(r) for c, r in self.pages.items()}
                del first_bytes
            del first
            _gc.collect()
            require(self.value is None or self.value['layout'] == self.layout and
                self.value['run'] == S.RUN_OBJECTS.encode(self.run) and self.value['source'] == bootstrap.source
                and self.value['block'] == self.block and self.value['model'] == self.model,D.PAYLOAD_FORK)
        except BaseException:
            self.journal.close()
            raise

    def initialize(self, observation):
        if self.value is not None:return
        require(not observation['head'] and observation['block'] == self.block,D.REFUSED_PREDECESSOR)
        relays=self.bootstrap.request('OwnerRelays',{})['relays']
        peers = publication_peers(relays)
        if self.pages is not None:
            self._stage_pages(self.pages.values(), self.bootstrap._end)
        body=dict(block=self.block,model=self.model,contribution_ids=[],consumed_vector=[],boundary=0,chunk=0)
        from mesh.runtime.fleet_cpu_frame import frame_for_rank
        frame=frame_for_rank(self.fleet,body,deadline=min(self.bootstrap._end,
            time.monotonic()+self.run['limits']['rpc_submit_deadline_ms']/1000))
        self.value=dict(v=2,layout=self.layout,run=S.RUN_OBJECTS.encode(self.run),source=self.bootstrap.source,
            block=self.block,model=self.model,relays=relays,peers=peers,q=frame['q'],head=frame['head'],
            frame=frame['frame'],index=0,receipts=[],pending=b'',deadline=b'',reply=b'')
        self.save()

    def _recipients(self, peers, offset):
        version = self.value.get('v', 1)
        require(type(version) is int and version in (1, 2), D.REFUSED_STATE)
        if version == 1:
            return peers[offset]
        require(offset % 3 == 0, D.PAYLOAD_FORK)
        return tuple(peers[offset:offset+3])

    def _uploads_list(self):
        v = self.value
        if self.pages is None:
            page_cids = getattr(self, '_page_cids', ())
            page_sizes = getattr(self, '_page_sizes', {})
            cache_key = ('cids', len(page_cids), v['frame'])
            cached = getattr(self, '_cached_uploads', None)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            page_count = 8 * S.BULK_BYTES // (P.policy(self.run)['page_bytes'] + 4096)
            require(page_count > 0, D.REFUSED_LIMIT)
            uploads = [
                dict(
                    kind='block-state-pages',
                    cids=list(page_cids[start:start + page_count]),
                    byte_length=sum(page_sizes.get(c, 0) for c in page_cids[start:start + page_count]),
                )
                for start in range(0, len(page_cids), page_count)
            ]
            uploads.append(dict(kind='evl-frame', frame=v['frame']))
            self._cached_uploads = (cache_key, uploads)
            return uploads
        cache_key = (id(self.pages), len(self.pages), v['frame'])
        cached = getattr(self, '_cached_uploads', None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        pages = list(self.pages.values())
        page_count = 8*S.BULK_BYTES//(P.policy(self.run)['page_bytes']+4096)
        require(page_count > 0, D.REFUSED_LIMIT)
        uploads = [dict(kind='block-state-pages', pages=pages[start:start+page_count])
            for start in range(0, len(pages), page_count)]
        require(all(len(cbor.encode(body)) <= 8*S.BULK_BYTES for body in uploads), D.REFUSED_LIMIT)
        uploads.append(dict(kind='evl-frame', frame=v['frame']))
        self._cached_uploads = (cache_key, uploads)
        return uploads

    def _action(self):
        v = self.value
        if v.get('v', 1) == 1:
            return super()._action()
        uploads = self._uploads_list()
        n_peers = len(v['peers'])
        n = len(uploads) * n_peers
        i = v['index']
        if i < n:
            batch_idx, peer_off = divmod(i, n_peers)
            return 'upload', uploads[batch_idx], self._recipients(v['peers'], peer_off)
        if i < n + 2:
            return 'ack', dict(kind='fold', q=v['q'], heads=[v['head']]), self._recipients(v['peers'][:2], i - n)
        if i == n + 2:
            return 'import', dict(kind='fold-import', q=v['q'], heads=[self._head()], receipts=v['receipts']), None
        if i == n + 3:
            return 'publish', dict(q=v['q'], heads=[self._head()], boundary=0, chunk=0), None
        return None

    def _stage_pages(self, pages, deadline):
        # Native v4 stores both index and data pages. Its descriptor names
        # index CIDs; data pages are bound by those indices. Restage the exact
        # resident capture on retry, within the original action allocation.
        from concurrent.futures import ThreadPoolExecutor
        from mesh.node_supervisor.rank_bridge import RankClient
        from mesh.runtime.committed_reads import ReadBudget
        require(deadline <= self.bootstrap._end, D.PAYLOAD_FORK)
        budget = ReadBudget(deadline, self.fleet.client.endpoint.cancel)
        pages_list = list(pages)
        total_pages = len(pages_list)
        cids = []
        for raw in pages_list:
            budget.check()
            cid = ids.cid(raw)
            require(self.pages.get(cid) == raw, D.REFUSED_DIGEST)
            cids.append(cid)
        is_rank_client = (
            isinstance(self.fleet.client, RankClient)
            or type(self.fleet.client).__name__ == 'RankClient'
        )
        if is_rank_client and total_pages >= 2:
            # Pack up to 2 x 512 KiB pages per 1 MiB IPC frame and pipeline 4 frames
            # concurrently (matching rank_bridge.MAX_OUTSTANDING=4).
            max_batch_bytes = S.BULK_BYTES + (16 << 10)
            batches = []
            cur_cids, cur_raws, cur_bytes = [], [], 0
            for cid, raw in zip(cids, pages_list):
                if cur_raws and (cur_bytes + len(raw) > max_batch_bytes or len(cur_raws) >= 16):
                    batches.append((cur_cids, cur_raws))
                    cur_cids, cur_raws, cur_bytes = [], [], 0
                cur_cids.append(cid)
                cur_raws.append(raw)
                cur_bytes += len(raw)
            if cur_raws:
                batches.append((cur_cids, cur_raws))

            def _send_batch(item):
                b_cids, b_raws = item
                budget.check()
                if len(b_raws) == 1:
                    res = self.fleet.client.request('StatePageStage', dict(raw=b_raws[0]), deadline=deadline)
                    require(res == dict(cid=b_cids[0]), D.REFUSED_DIGEST)
                else:
                    res = self.fleet.client.request('StatePageStage', dict(raws=b_raws), deadline=deadline)
                    require(res == dict(cids=b_cids), D.REFUSED_DIGEST)
                return b_cids

            done = 0
            last_log = time.monotonic()
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='stage-pages') as pool:
                for b_cids in pool.map(_send_batch, batches):
                    self._staged_cids.update(b_cids)
                    done += len(b_cids)
                    now = time.monotonic()
                    if total_pages >= 64 and (now - last_log) >= 30.0:
                        last_log = now
                        print(
                            f"NATIVE_INITIAL_STAGE_PAGES block={self.block} done={done}/{total_pages}",
                            flush=True,
                        )
            budget.check()
            return cids

        last_log = time.monotonic()
        for idx, (cid, raw) in enumerate(zip(cids, pages_list), 1):
            budget.check()
            result = self.fleet.client.request('StatePageStage', dict(raw=raw), deadline=deadline)
            require(result == dict(cid=cid), D.REFUSED_DIGEST)
            self._staged_cids.add(cid)
            now = time.monotonic()
            if total_pages >= 64 and (now - last_log) >= 30.0:
                last_log = now
                print(
                    f"NATIVE_INITIAL_STAGE_PAGES block={self.block} done={idx}/{total_pages}",
                    flush=True,
                )
        budget.check()
        return cids

    def _restage_from_backend(self, deadline):
        import gc as _gc
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_native_pages import stage_state_pages
        cancel = getattr(getattr(self.fleet.client, 'endpoint', None), 'cancel', None)
        first = self.backend.capture_initial_block(self.block)
        try:
            model, page_cids, page_sizes = stage_state_pages(
                self.fleet, first, block=self.block, term=1, fold_seq=1,
                budget=ReadBudget(min(deadline, self.bootstrap._end), cancel),
                return_inventory=True,
                run_object=self.run,
            )
            require(model == self.model, D.REFUSED_DIGEST)
            self._staged_cids.update(page_cids)
            self._page_cids = page_cids
            self._page_sizes = page_sizes
        finally:
            del first
            _gc.collect()

    def _prepare_page_upload(self, pages_or_cids, deadline):
        if self.pages is None:
            cids = list(pages_or_cids)
            try:
                return self.fleet.prepare_upload_pages(cids, deadline=deadline)
            except DynError as exc:
                if exc.status not in (D.NOT_FOUND, D.REFUSED_STATE, D.REFUSED_DIGEST):
                    raise
                for cid in cids:
                    self._staged_cids.discard(cid)
            self._restage_from_backend(deadline)
            return self.fleet.prepare_upload_pages(cids, deadline=deadline)
        pages = pages_or_cids
        cids = [ids.cid(raw) for raw in pages]
        if all(cid in self._staged_cids and self.pages.get(cid) == raw for cid, raw in zip(cids, pages)):
            try:
                return self.fleet.prepare_upload_pages(cids, deadline=deadline)
            except DynError as exc:
                if exc.status not in (D.NOT_FOUND, D.REFUSED_STATE, D.REFUSED_DIGEST):
                    raise
                for cid in cids:
                    self._staged_cids.discard(cid)
        cids = self._stage_pages(pages, deadline)
        return self.fleet.prepare_upload_pages(cids, deadline=deadline)

    def prepare_action(self):
        current=self.bootstrap.check()
        require(not current['head'],D.REFUSED_PREDECESSOR)

    def preparation_input(self, kind, body, peer):
        if isinstance(peer, tuple):
            # OwnerSendMany immediately enforces cut.current_relays(peers, exact=True)
            # right before sending. Avoid duplicating those 3 relay-eligibility RPCs
            # on every upload batch; keep the pre-check for ack actions.
            if kind == 'upload':
                return
            result = self.bootstrap.request('OwnerRelays', dict(peer_ids=list(peer), exact=True))
            require([row['peer_id'] for row in result['relays']] == list(peer), D.NOT_IN_RELAY_SET)
        elif peer is not None:
            result=self.bootstrap.request('OwnerRelays',dict(peer_id=peer))
            require(result['relay']['peer_id'] == peer,D.NOT_IN_RELAY_SET)

    def _publish_upload_window(self, uploads, peers, window_size=3):
        """Pipeline up to 3 concurrent block-state-pages OwnerSendMany batches (leaving 1/4 RankBridge slot free)."""
        from concurrent.futures import ThreadPoolExecutor
        from mesh.participant.session import RETRYABLE
        from mesh.wire.status import SUCCESS

        v = self.value
        n_peers = len(peers)
        page_batches = len(uploads) - 1  # final element is evl-frame
        retryable = (*RETRYABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE)

        if self._pub_t0 is None:
            self._pub_t0 = time.monotonic()
            self._pub_last_log = self._pub_t0

        window = v.get('window')
        if not window:
            batch_start = v['index'] // n_peers
            batch_end = min(page_batches, batch_start + window_size)
            if batch_end - batch_start < 2:
                return False
            self.prepare_action()
            deadline = min(
                self.bootstrap._end,
                time.monotonic() + self.run['limits']['rpc_submit_deadline_ms'] / 1000.0,
            )
            deadline_raw = cbor.f64be(deadline)

            def _prep_one(bi):
                body = uploads[bi]
                while True:
                    require(time.monotonic() < deadline, D.UNKNOWN_COMMIT)
                    try:
                        pend = self._prepare_page_upload(
                            body['cids'] if 'cids' in body else body['pages'], deadline,
                        )
                        return dict(
                            batch_idx=bi,
                            pending=pend,
                            deadline=deadline_raw,
                            reply=[b''] * n_peers,
                        )
                    except DynError as exc:
                        if exc.status not in retryable or time.monotonic() >= deadline:
                            raise
                        time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

            with ThreadPoolExecutor(max_workers=batch_end - batch_start, thread_name_prefix='pub-prep') as pool:
                window = list(pool.map(_prep_one, range(batch_start, batch_end)))
            v['window'] = window
            self.save()

        def _send_one(entry):
            body = uploads[entry['batch_idx']]
            cids = list(body['cids']) if 'cids' in body else [ids.cid(raw) for raw in body['pages']]
            expected = cbor.encode(dict(cid=cids[0]) if len(cids) == 1 else dict(cids=cids))
            entry_deadline = cbor.from_f64be(entry['deadline'])
            require(entry_deadline <= self.bootstrap._end, D.PAYLOAD_FORK)
            replies = entry['reply']
            require(type(replies) is list and len(replies) == n_peers, D.REFUSED_RECEIPT)
            while missing := [i for i, raw in enumerate(replies) if not raw]:
                require(time.monotonic() < entry_deadline, D.UNKNOWN_COMMIT)
                try:
                    batch = self.fleet.send_many(entry['pending'], peer_ids=[peers[i] for i in missing])
                except DynError as exc:
                    if exc.status not in retryable or time.monotonic() >= entry_deadline:
                        raise
                else:
                    require(type(batch) is list and len(batch) == len(missing), D.REFUSED_RECEIPT)
                    terminal = []
                    for i, reply in zip(missing, batch):
                        status = D(reply['status'])
                        if status in SUCCESS:
                            require(reply['body'] == expected, D.REFUSED_DIGEST)
                            replies[i] = cbor.encode(reply)
                        elif status not in retryable:
                            terminal.append(status)
                    if terminal:
                        raise DynError(terminal[0])
                if any(not raw for raw in replies):
                    time.sleep(min(0.02, max(0.0, entry_deadline - time.monotonic())))
            for raw in replies:
                reply = cbor.decode(raw)
                require(D(reply['status']) in SUCCESS and reply['body'] == expected, D.REFUSED_DIGEST)

        try:
            with ThreadPoolExecutor(max_workers=len(window), thread_name_prefix='pub-send') as pool:
                futs = [pool.submit(_send_one, entry) for entry in window]
                for fut in futs:
                    fut.result()
        except BaseException:
            self.save()
            raise

        def _retire_one(entry):
            entry_deadline = cbor.from_f64be(entry['deadline'])
            self.fleet.retire(entry['pending'], deadline=entry_deadline)

        with ThreadPoolExecutor(max_workers=len(window), thread_name_prefix='pub-retire') as pool:
            futs = [pool.submit(_retire_one, entry) for entry in window]
            for fut in futs:
                fut.result()

        prev_actions = self._pub_upload_actions
        for entry in window:
            body = uploads[entry['batch_idx']]
            self._pub_upload_actions += 1
            self._pub_upload_bytes += (
                int(body['byte_length']) if 'byte_length' in body
                else sum(len(p) for p in body.get('pages', ()))
            )
        v['index'] += len(window) * n_peers
        v.pop('window', None)
        self.save()

        now = time.monotonic()
        if (
            self._pub_t0 is not None
            and (
                (self._pub_upload_actions // 30) > (prev_actions // 30)
                or self._pub_last_log is None
                or (now - self._pub_last_log) >= PROGRESS_LOG_INTERVAL_S
            )
        ):
            dt = max(1e-3, now - self._pub_t0)
            mib_s = (self._pub_upload_bytes / (1024 * 1024)) / dt
            print(
                f"NATIVE_INITIAL_PUB_RATE block={self.block} batches={self._pub_upload_actions} "
                f"mib={self._pub_upload_bytes / (1024 * 1024):.1f} elapsed_s={dt:.1f} rate_mib_s={mib_s:.2f}",
                flush=True,
            )
            self._pub_last_log = now
        return True

    def publish(self, observation):
        self.initialize(observation)
        while True:
            v = self.value
            if (
                v.get('v', 1) == 2
                and len(v['peers']) == 3
                and not v['pending']
                and not v['deadline']
                and not v['reply']
            ):
                uploads = self._uploads_list()
                page_limit = (len(uploads) - 1) * len(v['peers'])
                if v.get('window') or (v['index'] < page_limit and v['index'] % len(v['peers']) == 0):
                    if self._publish_upload_window(uploads, tuple(v['peers']), window_size=3):
                        continue
            action = self._action()
            if action is None:
                break
            self._publish_action(action)

    def _publish_action(self, action):
        kind, body, _peers = action
        if kind == 'upload' and self._pub_t0 is None:
            self._pub_t0 = time.monotonic()
            self._pub_last_log = self._pub_t0
        super()._publish_action(action)
        if kind == 'upload' and isinstance(body, dict) and body.get('kind') == 'block-state-pages':
            self._pub_upload_actions += 1
            self._pub_upload_bytes += (
                int(body['byte_length']) if 'byte_length' in body
                else sum(len(p) for p in body.get('pages', ()))
            )
            now = time.monotonic()
            if (
                self._pub_t0 is not None
                and (
                    self._pub_upload_actions % 30 == 0
                    or self._pub_last_log is None
                    or (now - self._pub_last_log) >= PROGRESS_LOG_INTERVAL_S
                )
            ):
                dt = max(1e-3, now - self._pub_t0)
                mib_s = (self._pub_upload_bytes / (1024 * 1024)) / dt
                print(
                    f"NATIVE_INITIAL_PUB_RATE block={self.block} batches={self._pub_upload_actions} "
                    f"mib={self._pub_upload_bytes / (1024 * 1024):.1f} elapsed_s={dt:.1f} rate_mib_s={mib_s:.2f}",
                    flush=True,
                )
                self._pub_last_log = now

    def _prepare_pending(self, action):
        # The initial frame, every replica Put and both ACKs belong to the
        # original assignment. No retained signature can extend T_ready.
        return super()._prepare_pending(action, deadline_limit=self.bootstrap._end)

    def run_initial(self):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        try:
            current=self.bootstrap.check()
            if current['head']:
                require(self.value is not None and current['head'] ==
                    E.HEAD.encode(self._head()),
                    D.REFUSED_RECEIPT)
                require(not self.value['pending'],D.UNKNOWN_COMMIT,
                        'observed initial head cannot retire an unknown original RPC')
                return
            self.publish(current)
            # A successful send is followed by the actual accepted head read.
            # This wait creates no replacement mutation or extended deadline.
            while True:
                try:
                    current=self.bootstrap.check()
                except DynError as exc:
                    if exc.status not in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
                                          D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                        raise
                    require(time.monotonic() < self.bootstrap._end, D.UNKNOWN_COMMIT)
                    require(not self.fleet.client.endpoint.cancel.wait(.1), D.REVOKED)
                    continue
                if current['head']:
                    require(current['head'] == E.HEAD.encode(self._head()),D.REFUSED_RECEIPT)
                    return
                require(not self.fleet.client.endpoint.cancel.wait(.02),D.REVOKED)
        finally:self.close()


def first_frame_proof(owner, cut, *, block, model):
    """Select the independent precommit proof for the installed first-frame head.

    Selection binds the owner's physical capture to the verifier's signed
    output on this accepted cut. E still reconstructs the complete proof and
    compares its full authority, live leases and inputs in the publication CAS.
    """
    from mesh.wire import envelope
    initial = NativeInitialization.from_cut(owner, cut)
    require(initial.has_initial_parent and cut.head_optional(block) is None, D.REFUSED_PREDECESSOR)
    records = CutRecords(cut, block)
    source = initial.check_source(records, block)
    now_ms = time.time_ns() // 1_000_000
    expires_ms = source['assigned_unix_ms'] + cut._run['timing']['T_ready']
    require(source['assigned_unix_ms'] <= now_ms < expires_ms,
        D.REFUSED_DEADLINE)
    parent = records.get(S.rest('native-initial-parent', block)).value
    assigned = records.decoded(S.rest('proof-assignment', block), S.ASSIGNMENT_EVIDENCE)
    assignment_cut = records.decoded(S.rest('proof-assignment-source', block), S.ASSIGNMENT_CUT)
    require(assigned is not None and assignment_cut is not None, D.RETRY_UNAVAILABLE)
    run = cut._run
    empty = cbor.encode([])
    require(S.binding_of(assigned) == cut.binding and assigned['object_id'] == str(block) and
        (assigned['owner_pid'], assigned['owner_inc'], assigned['term']) ==
        (source['holder_pid'], source['holder_inc'], 1) and
        assigned['policy_cid'] == ids.cid(S.RUN_OBJECTS.encode(run)) and
        assigned['source_cid'] == ids.cid(S.ASSIGNMENT_CUT.encode(assignment_cut)) and
        assigned['verifier_pid'] in run['verification_policy']['trusted_verifiers'], D.REFUSED_BINDING)
    verifier = cut.current_participant(assigned['verifier_pid']).value
    require(verifier['incarnation'] == assigned['verifier_inc'] and verifier['status'] == 'live' and
        not verifier.get('pending_revoke_id') and
        ids.participant_id(verifier['node_pubkey']) == assigned['verifier_pid'] and
        all(key != S.rest('fence', assigned['verifier_pid'], assigned['verifier_inc'])
            for _, _, key in cut._rows), D.REFUSED_AUTH)
    own_class = initial.owners[block]['capacity_class']
    require(assignment_cut == dict(v=1, **cut.binding, kind='fold', object_id=str(block), term=1,
        generation=run['standby_policy']['standby_generation'], sequence=1, role='verifier',
        owner_class=own_class, verifier_class=verifier['capacity_class']), D.REFUSED_BINDING)
    rule = run['recompute_policy']
    if rule['mode'] == 'canonical-recompute':
        require(verifier['capacity_class'] == rule['canonical_class'] and
            (own_class == verifier['capacity_class'] or assigned['owner_pid'] in
             run['verification_policy']['trusted_verifiers']), D.REFUSED_POLICY)
    else:
        require(rule['mode'] == 'same-class' and own_class == verifier['capacity_class'], D.REFUSED_POLICY)
    page = P.describe(model, run_object=run, block=block, term=1, fold_seq=1)
    require(page is not None and (page['v'], page['term'], page['fold_seq']) == (5, 1, 1) and
        page['state_digest'] == S.NATIVE_INITIAL_PARENT.decode(parent)['state_digest'], D.REFUSED_DIGEST)
    proof = records.get(S.rest('verifier', block))
    require(proof is not None, D.RETRY_UNAVAILABLE)
    signed = envelope.verify('candidate-preimage', proof.value, verifier['node_pubkey'],
        max_size=min(run['limits']['max_value_bytes'], S.CONTROL_BYTES))
    body = S.CANDIDATE_PREIMAGE.decode(signed.body_bytes)
    # Construct the original W6 cut from the independently assigned source,
    # empty screened input, and exact signed run geometry. A proof on another
    # accepted set cannot acquire this first frame's verifier field.
    from mesh.runtime.fleet_native_handoff import geometry
    g = geometry(run)
    candidate_cut = dict(v=1, **cut.binding, kind='fold', object_id=str(block), term=1, sequence=1,
        generation=assignment_cut['generation'], block=block, geometry_digest=ids.sha256(cbor.encode(
            dict(slots=[list(slot) for slot in g.slots], rank_count=g.rank_count, block=block))))
    for prefix, raw in (('parent', parent), ('assignment', S.ASSIGNMENT_EVIDENCE.encode(assigned)),
            ('evidence', empty), ('consumed_vector', empty), ('filtered_set', empty)):
        candidate_cut[prefix + '_cid'] = ids.cid(raw)
        candidate_cut[prefix + '_digest'] = ids.sha256(raw)
    require(body == dict(v=1, **cut.binding, kind='fold', object_id=str(block), term=1,
        parent_cid=ids.cid(parent), cut_cid=ids.cid(S.CANDIDATE_CUT.encode(candidate_cut)),
        state_cid=page['state_cid'], state_digest=page['state_digest'], rank_digests=page['rank_digests'],
        assignment_cid=candidate_cut['assignment_cid'], policy_cid=assigned['policy_cid'],
        capacity_class=verifier['capacity_class'], recompute_policy_cid=ids.cid(cbor.encode(rule))),
        D.REFUSED_DIGEST)
    if run['native_initialization']['v'] == 3:
        from mesh.control.services import native_initial_verifier as election
        from mesh.runtime.native_first_proof import check_proof_receipt, rows
        _, original_assignment, original_context = election.selection(initial, block)
        election.issued(records, initial, block, parent, original_assignment, original_context)
        check_proof_receipt(initial, records, block, proof)
        keys = rows(block)
        for suffix, expected in ((keys.cut, S.CANDIDATE_CUT.encode(candidate_cut)), (keys.evidence, empty),
                                (keys.consumed_vector, empty), (keys.filtered_set, empty)):
            row = records.get(suffix)
            require(row is not None and row.value == expected, D.REFUSED_RECEIPT)
    cut._participant_fences()
    cut._check_current()
    cut.budget.check()
    return ids.sha256(proof.value), expires_ms
