"""Native supervisor state/install sources through the CPU host's primitives.

These are real accepted E sources and physical-install comparisons. They do
not supply a missing numerical fold verifier, FAA round, handoff, or departure
producer and cannot independently make TrainerMounts ready.
"""
from mesh.control import schema as S
from mesh.control.services.genesis_producers import GenesisProducers, compare_frame_state_objects
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState,BLOCK_COMPONENTS,verify_committed_frames
from mesh.wire import cbor,ids
from mesh.wire.status import DynError, DynStatus as D


OPERATIONS = frozenset(('NativeStateSnapshot','NativeStateInstalled'))


def installed_lineage(run, block, head_bytes):
    from mesh.runtime.backbone.dyn_handlers import publication as E
    head = E.HEAD.decode(head_bytes)
    require(head['block'] == block, D.REFUSED_BINDING)
    return cbor.encode(dict(**S.binding_of(run), block=block, head_digest=ids.sha256(head_bytes),
                            term=head['term'], fold_seq=head['fold_seq']))


def pin(state, run, head_bytes):
    index = BLOCK_COMPONENTS.index('publication_lineage')
    components = list(state.components)
    rows = [(None, None, installed_lineage(run, state.block, head_bytes))]
    rows.extend(row for row in state._rows(components[index]) if row[0] is not None)
    components[index] = state._encode_rows(rows)
    # BlockInstallState checks every component and slot again at the new head.
    return BlockInstallState(state.geometry, state.block, tuple(components))


class SupervisorNativeState:
    def __init__(self,fleet):
        self.fleet = fleet
        self.run = S.RUN_OBJECTS.validate(fleet.learner.run_object)
        require(P.policy(self.run)['v'] == 4 and S.is_native_owner_layout(self.run),
                D.REFUSED_POLICY)
        self.sources = GenesisProducers(fleet.reads)

    def _page_fetcher(self, cut, *, deadline, cancel, record_into=None):
        local_pages = getattr(self.fleet, '_state_pages', None)
        mem = getattr(self.fleet, '_verified_committed_pages', None)
        mem_pages = mem[1] if (isinstance(mem, tuple) and len(mem) == 2 and isinstance(mem[1], dict)) else None
        def _fetch_page(cid):
            if mem_pages is not None:
                cached = mem_pages.get(cid)
                if cached is not None and ids.cid(cached) == cid:
                    if record_into is not None:
                        record_into[cid] = cached
                    return cached
            if local_pages is not None and hasattr(local_pages, 'try_read'):
                cached = local_pages.try_read(cid, deadline=deadline, cancel=cancel)
                if cached is not None:
                    if record_into is not None:
                        record_into[cid] = cached
                    return cached
            raw = cut.blob(cid)
            if record_into is not None:
                record_into[cid] = raw
            return raw
        return _fetch_page

    def _state(self,cut,block,*,deadline,cancel,resolved=None):
        from mesh.runtime.backbone.dyn_handlers import publication as E
        from mesh.runtime.fleet_native_pages import OFF_GIL_STATE_THRESHOLD_BYTES, read_verified_state
        # A completed native handoff retains the original publisher's E
        # head. Resolve that distinct source through the full I/E verifier;
        # ordinary same-term and replacement/READY checks below stay intact.
        from mesh.runtime.fleet_native_target_state import completed_handoff
        if resolved is not None:
            cut, own, head, member, doc = resolved
        else:
            own = self.sources.own(cut,block).value
            head = cut.head(block)
            if completed_handoff(cut, block, own, head.value):
                from mesh.runtime.fleet_native_target_state import read
                self.sources.check(cut)
                return read(cut,block)
            if head.value['term'] != own['term']:
                # Preserve the original replacement proof before refusing to serve
                # a frame that requires its own authenticated publisher.
                self.sources.head(cut, block)
            require(head.value['term'] == own['term'],D.RETRY_UNAVAILABLE,
                    'native replacement requires its original publisher source')
            member = cut.current_participant(own['holder_pid']).value
            require((member['incarnation'],member['status']) == (own['holder_inc'],'live') and
                ids.participant_id(member['node_pubkey']) == own['holder_pid'],D.REFUSED_AUTH)
            for _attempt in range(4):
                try:
                    payloads = verify_committed_frames(head.raw,binding=cut.binding,pubkey=member['node_pubkey'],
                        block=block,fetch_blob=cut.blob)
                    break
                except DynError as exc:
                    if exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3:
                        raise
                    cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                    require(self.sources.own(cut, block).value == own
                            and cut.head(block).raw == head.raw
                            and cut.current_participant(own['holder_pid']).value == member, D.REFUSED_PREDECESSOR)
            require(len(payloads) == 1,D.REFUSED_RECEIPT)
            model = E._payload(payloads[0])['model']
            doc = P.describe(model,run_object=self.run,block=block,term=head.value['term'],fold_seq=head.value['fold_seq'])
            require(doc is not None and doc['v'] == 5,D.REFUSED_POLICY,'complete native state source required')
        local_pages = getattr(self.fleet, '_state_pages', None)
        if local_pages is not None:
            self.fleet.reads._local_state_pages = local_pages
        retain_in_mem = (doc['byte_length'] < OFF_GIL_STATE_THRESHOLD_BYTES) or (local_pages is None)
        fetched = {} if retain_in_mem else None
        committed = read_verified_state(
            doc, self._page_fetcher(cut, deadline=deadline, cancel=cancel, record_into=fetched),
            run_object=self.run, deadline=deadline, cancel=cancel,
        )
        if fetched:
            # Cache the CID-verified pages for small heads in memory so the
            # subsequent NativeStateInstalled / validate_installed_state checks
            # verify every byte locally without re-pulling over the network.
            # Multi-GiB heads read from NVMe-backed local_pages to avoid pinning
            # 4+ GiB of supervisor RAM alongside the learner.
            prev = getattr(self.fleet, '_verified_committed_pages', None)
            merged = dict(prev[1]) if (isinstance(prev, tuple) and len(prev) == 2 and prev[0] == head.raw) else {}
            merged.update(fetched)
            self.fleet._verified_committed_pages = (head.raw, merged)
            self.fleet.reads._verified_state_pages = (head.raw, merged)
        actual = pin(committed, self.run, head.raw)
        from mesh.runtime.fleet_handoff import validate_geometry
        validate_geometry(actual.geometry, self.run)
        compare_frame_state_objects(actual, committed, head.raw, binding=cut.binding, run=cut._run)
        del committed
        # The original head proof and frame came from this cut. Check its
        # current owner, head bytes, member, fences and floor after page IO.
        # If a routine heartbeat advanced head_cid during multi-hundred-MiB
        # verification, re-verify the exact same head/owner/member/fences on
        # the current cut rather than livelocking.
        try:
            current = cut.record('ownership', f'head/{block}', E.HEAD, partition=cut._home(block))
            require(current.raw == head.raw and self.sources.own(cut, block).value == own and
                    cut.current_participant(own['holder_pid']).value == member, D.REFUSED_PREDECESSOR)
            cut._participant_fences()
            self.sources.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            fresh = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
            require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
            current = fresh.record('ownership', f'head/{block}', E.HEAD, partition=fresh._home(block))
            require(current.raw == head.raw and self.sources.own(fresh, block).value == own and
                    fresh.current_participant(own['holder_pid']).value == member, D.REFUSED_PREDECESSOR)
            fresh._participant_fences()
            self.sources.check(fresh)
        return actual,head

    def _fetch_missing_pages_to_local(self, cut, committed_doc, own, head, member, *, block, deadline, cancel):
        """Fetch any committed_doc pages absent from local SQLite and stage them in small batches."""
        store = self.fleet.state_pages_for(deadline=deadline, cancel=cancel)
        identity = (*S.binding_of(self.run), 'block', 'term', 'fold_seq', 'state_cid')

        def _fetch_blob(cid):
            nonlocal cut
            for _attempt in range(4):
                try:
                    return cut.blob(cid)
                except DynError as exc:
                    if exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3:
                        raise
                    cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                    require(self.sources.own(cut, block).value == own
                            and cut.head(block).raw == head.raw
                            and cut.current_participant(own['holder_pid']).value == member,
                            D.REFUSED_PREDECESSOR)

        batch = {}

        def _flush():
            if batch:
                store.stage_pages(dict(batch), deadline=deadline, cancel=cancel)
                batch.clear()

        for group_cid in committed_doc['page_cids']:
            group_raw = store.try_read(group_cid, deadline=deadline, cancel=cancel)
            if group_raw is None:
                group_raw = _fetch_blob(group_cid)
                require(type(group_raw) is bytes and 0 < len(group_raw) <= S.BULK_BYTES
                        and ids.cid(group_raw) == group_cid, D.REFUSED_DIGEST)
                batch[group_cid] = group_raw
                if len(batch) >= 16:
                    _flush()
            group = S.BLOCK_STATE_PAGE_V5.decode(group_raw)
            require(all(group[k] == committed_doc[k] for k in identity) and group['kind'] == 'index',
                    D.REFUSED_BINDING)
            for data_cid in group['data_cids']:
                if store.try_read(data_cid, deadline=deadline, cancel=cancel) is None:
                    data_raw = _fetch_blob(data_cid)
                    require(type(data_raw) is bytes and 0 < len(data_raw) <= S.BULK_BYTES
                            and ids.cid(data_raw) == data_cid, D.REFUSED_DIGEST)
                    batch[data_cid] = data_raw
                    if len(batch) >= 16:
                        _flush()
        _flush()
        return cut

    def request(self,op,body,*,deadline,cancel):
        require(op in OPERATIONS and type(body) is dict and
            set(body) == ({'block'} if op == 'NativeStateSnapshot' else {'block','model'}),D.REFUSED_BINDING)
        require(type(body['block']) is int and 0 <= body['block'] < self.run['geometry']['B'],D.REFUSED_BINDING)
        budget = ReadBudget(deadline,cancel)
        budget.check()
        self.fleet.learner._check()
        cut = self.fleet.reads.cut(deadline=deadline,cancel=cancel)
        require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run),D.WRONG_RUN)
        resolved_snapshot = None
        if op == 'NativeStateSnapshot':
            from pathlib import Path
            from mesh.runtime.backbone.dyn_handlers import publication as E
            from mesh.runtime.fleet_native_pages import (
                OFF_GIL_STATE_THRESHOLD_BYTES, prepare_snapshot_off_gil,
            )
            from mesh.runtime.fleet_native_target_state import completed_handoff
            journal_path = getattr(self.fleet.journal, 'path', None)
            if journal_path is not None and Path(journal_path).is_file():
                block = body['block']
                own = self.sources.own(cut, block).value
                head = cut.head(block)
                if not completed_handoff(cut, block, own, head.value) and head.value['term'] == own['term']:
                    member = cut.current_participant(own['holder_pid']).value
                    require((member['incarnation'], member['status']) == (own['holder_inc'], 'live')
                            and ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
                    for _attempt in range(4):
                        try:
                            payloads = verify_committed_frames(
                                head.raw, binding=cut.binding, pubkey=member['node_pubkey'],
                                block=block, fetch_blob=cut.blob,
                            )
                            break
                        except DynError as exc:
                            if exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3:
                                raise
                            cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                            require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                            require(self.sources.own(cut, block).value == own
                                    and cut.head(block).raw == head.raw
                                    and cut.current_participant(own['holder_pid']).value == member,
                                    D.REFUSED_PREDECESSOR)
                    require(len(payloads) == 1, D.REFUSED_RECEIPT)
                    model = E._payload(payloads[0])['model']
                    committed_doc = P.describe(
                        model, run_object=self.run, block=block,
                        term=head.value['term'], fold_seq=head.value['fold_seq'],
                    )
                    require(committed_doc is not None and committed_doc['v'] == 5, D.REFUSED_POLICY,
                            'complete native state source required')
                    if committed_doc['byte_length'] >= OFF_GIL_STATE_THRESHOLD_BYTES:
                        self.fleet.state_pages_for(deadline=deadline, cancel=cancel)
                        prepared = prepare_snapshot_off_gil(
                            self.run, journal_path, committed_doc, head.raw, block, cut.binding,
                            deadline=deadline, cancel=cancel,
                        )
                        if not prepared.get('ok') and prepared.get('missing_local'):
                            cut = self._fetch_missing_pages_to_local(
                                cut, committed_doc, own, head, member,
                                block=block, deadline=deadline, cancel=cancel,
                            )
                            prepared = prepare_snapshot_off_gil(
                                self.run, journal_path, committed_doc, head.raw, block, cut.binding,
                                deadline=deadline, cancel=cancel,
                            )
                        if prepared.get('ok'):
                            try:
                                current = cut.record('ownership', f'head/{block}', E.HEAD, partition=cut._home(block))
                                require(current.raw == head.raw and self.sources.own(cut, block).value == own
                                        and cut.current_participant(own['holder_pid']).value == member,
                                        D.REFUSED_PREDECESSOR)
                                cut._participant_fences()
                                self.sources.check(cut)
                            except DynError as exc:
                                if exc.status != D.HEAD_BELOW_FLOOR:
                                    raise
                                cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                                require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                                current = cut.record('ownership', f'head/{block}', E.HEAD, partition=cut._home(block))
                                require(current.raw == head.raw and self.sources.own(cut, block).value == own
                                        and cut.current_participant(own['holder_pid']).value == member,
                                        D.REFUSED_PREDECESSOR)
                                cut._participant_fences()
                                self.sources.check(cut)
                            return dict(
                                model=prepared['model'],
                                head=head.raw,
                                state_digest=prepared['state_digest'],
                                rank_digests=list(prepared['rank_digests']),
                                source_head_cid=cut.head_cid,
                            )
                    resolved_snapshot = (cut, own, head, member, committed_doc)
                else:
                    if completed_handoff(cut, block, own, head.value):
                        from mesh.runtime.fleet_native_target_state import read
                        self.sources.check(cut)
                        expected, head = read(cut, block)
                        model, pages = P.prepare(expected.to_bytes(), run_object=self.run, block=body['block'],
                            term=head.value['term'], fold_seq=head.value['fold_seq'])
                        store = self.fleet.state_pages_for(deadline=deadline, cancel=cancel)
                        store.stage_pages(pages, deadline=deadline, cancel=cancel)
                        del pages
                        result = dict(model=model, head=head.raw, state_digest=expected.state_digest,
                            rank_digests=list(expected.rank_digests()), source_head_cid=cut.head_cid)
                        del expected
                        import gc as _gc
                        _gc.collect()
                        return result
                    self.sources.head(cut, block)
                    require(head.value['term'] == own['term'], D.RETRY_UNAVAILABLE,
                            'native replacement requires its original publisher source')
        if op == 'NativeStateInstalled':
            require(self.fleet.journal.same_boot, D.UNKNOWN_COMMIT,
                    'physical install cannot inherit an old-boot report')
            from pathlib import Path
            from mesh.runtime.backbone.dyn_handlers import publication as E
            from mesh.runtime.fleet_native_pages import (
                OFF_GIL_STATE_THRESHOLD_BYTES, verify_installed_pair_off_gil,
            )
            from mesh.runtime.fleet_native_target_state import completed_handoff
            journal_path = getattr(self.fleet.journal, 'path', None)
            if journal_path is not None and Path(journal_path).is_file():
                block = body['block']
                installed_doc = P.descriptor_schema(self.run).decode(body['model'])
                require(installed_doc['block'] == block
                        and S.binding_of(installed_doc) == S.binding_of(self.run), D.REFUSED_BINDING)
                if (installed_doc.get('v') == 5
                        and installed_doc['byte_length'] >= OFF_GIL_STATE_THRESHOLD_BYTES):
                    own = self.sources.own(cut, block).value
                    head = cut.head(block)
                    if not completed_handoff(cut, block, own, head.value) and head.value['term'] == own['term']:
                        member = cut.current_participant(own['holder_pid']).value
                        require((member['incarnation'], member['status']) == (own['holder_inc'], 'live')
                                and ids.participant_id(member['node_pubkey']) == own['holder_pid'], D.REFUSED_AUTH)
                        for _attempt in range(4):
                            try:
                                payloads = verify_committed_frames(
                                    head.raw, binding=cut.binding, pubkey=member['node_pubkey'],
                                    block=block, fetch_blob=cut.blob,
                                )
                                break
                            except DynError as exc:
                                if exc.status != D.HEAD_BELOW_FLOOR or _attempt >= 3:
                                    raise
                                cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                                require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                                require(self.sources.own(cut, block).value == own
                                        and cut.head(block).raw == head.raw
                                        and cut.current_participant(own['holder_pid']).value == member,
                                        D.REFUSED_PREDECESSOR)
                        require(len(payloads) == 1, D.REFUSED_RECEIPT)
                        model = E._payload(payloads[0])['model']
                        committed_doc = P.describe(
                            model, run_object=self.run, block=block,
                            term=head.value['term'], fold_seq=head.value['fold_seq'],
                        )
                        if committed_doc is not None and committed_doc.get('v') == 5:
                            verified = verify_installed_pair_off_gil(
                                self.run, journal_path, installed_doc, committed_doc, head.raw,
                                block, cut.binding, check_pin=True, deadline=deadline, cancel=cancel,
                            )
                            if verified.get('ok'):
                                try:
                                    current = cut.record('ownership', f'head/{block}', E.HEAD, partition=cut._home(block))
                                    require(current.raw == head.raw and self.sources.own(cut, block).value == own
                                            and cut.current_participant(own['holder_pid']).value == member,
                                            D.REFUSED_PREDECESSOR)
                                    cut._participant_fences()
                                    self.sources.check(cut)
                                except DynError as exc:
                                    if exc.status != D.HEAD_BELOW_FLOOR:
                                        raise
                                    cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                                    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run),
                                            D.WRONG_RUN)
                                    current = cut.record('ownership', f'head/{block}', E.HEAD,
                                                         partition=cut._home(block))
                                    require(current.raw == head.raw and self.sources.own(cut, block).value == own
                                            and cut.current_participant(own['holder_pid']).value == member,
                                            D.REFUSED_PREDECESSOR)
                                    cut._participant_fences()
                                    self.sources.check(cut)
                                result = dict(
                                    state_digest=verified['state_digest'],
                                    rank_digests=list(verified['rank_digests']),
                                    head_digest=verified['head_digest'],
                                    source_head_cid=cut.head_cid,
                                )
                                self.retain_install(cut, block, result)
                                try:
                                    cut._participant_fences()
                                    self.sources.check(cut)
                                except DynError as exc:
                                    if exc.status != D.HEAD_BELOW_FLOOR:
                                        raise
                                    cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                                    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run),
                                            D.WRONG_RUN)
                                    require(self.sources.head(cut, block).raw == head.raw, D.REFUSED_PREDECESSOR)
                                    cut._participant_fences()
                                    self.sources.check(cut)
                                    result['source_head_cid'] = cut.head_cid
                                self.fleet.learner._check()
                                budget.check()
                                with budget.locked(self.fleet.journal.lock):
                                    try:
                                        cut._check_current()
                                    except DynError as exc:
                                        if exc.status != D.HEAD_BELOW_FLOOR:
                                            raise
                                        cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                                        require(self.sources.head(cut, block).raw == head.raw, D.REFUSED_PREDECESSOR)
                                        cut._check_current()
                                    self.fleet.native_owner_readback = (
                                        cancel, block, result['head_digest'], result['state_digest'])
                                return result
        expected,head = self._state(cut,body['block'],deadline=deadline,cancel=cancel,resolved=resolved_snapshot)
        if op == 'NativeStateSnapshot':
            model,pages = P.prepare(expected.to_bytes(),run_object=self.run,block=body['block'],
                term=head.value['term'],fold_seq=head.value['fold_seq'])
            store = self.fleet.state_pages_for(deadline=deadline, cancel=cancel)
            store.stage_pages(pages, deadline=deadline, cancel=cancel)
            del pages
            result = dict(model=model,head=head.raw,state_digest=expected.state_digest,
                rank_digests=list(expected.rank_digests()),source_head_cid=cut.head_cid)
            del expected
            import gc as _gc
            _gc.collect()
        else:
            require(self.fleet.journal.same_boot,D.UNKNOWN_COMMIT,
                    'physical install cannot inherit an old-boot report')
            store = self.fleet.state_pages_for(deadline=deadline, cancel=cancel)
            actual = store.assemble_state(body['model'],block=body['block'],deadline=deadline,cancel=cancel)
            require(actual.geometry == expected.geometry and actual.block == expected.block
                    and actual.components == expected.components, D.REFUSED_DIGEST)
            del expected
            import gc as _gc
            _gc.collect()
            # This is the SAME full source/lineage/intake checker used by the
            # CPU supervisor's opening and exact installation path.
            try:
                cut._check_current()
            except DynError as exc:
                if exc.status != D.HEAD_BELOW_FLOOR:
                    raise
                cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
            if cut.ownership(body['block']).value['term'] != head.value['term']:
                from mesh.runtime.fleet_native_target_state import read
                target,original = read(cut,body['block'])
                require(original.raw == head.raw and actual.geometry == target.geometry
                        and actual.block == target.block and actual.components == target.components, D.REFUSED_DIGEST)
                del target
            else:
                # _state() above already authenticated head.raw, member, frame
                # payloads, every committed page, and verified actual == expected.
                # Only fall back to a second full page read if head changed.
                cur_own = self.sources.own(cut, body['block']).value
                cur_head = self.sources.head(cut, body['block'])
                if cur_head.raw == head.raw and cur_head.value['term'] == cur_own['term']:
                    from mesh.runtime.dyn_ownership.handoff import validate_exact_state
                    cur_member = cut.current_participant(cur_own['holder_pid']).value
                    require((cur_member['incarnation'], cur_member['status']) == (cur_own['holder_inc'], 'live')
                            and ids.participant_id(cur_member['node_pubkey']) == cur_own['holder_pid'], D.REFUSED_AUTH)
                    validate_exact_state(actual, head_bytes=cur_head.raw, binding=cut.binding, run_object=cut._run)
                else:
                    self.sources.validate_installed_state(cut, actual)
            try:
                cut._check_current()
            except DynError as exc:
                if exc.status != D.HEAD_BELOW_FLOOR:
                    raise
                cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
                require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                require(self.sources.head(cut, body['block']).raw == head.raw, D.REFUSED_PREDECESSOR)
            result = dict(state_digest=actual.state_digest,rank_digests=list(actual.rank_digests()),
                head_digest=ids.sha256(head.raw),source_head_cid=cut.head_cid)
            # Match the CPU exact-install host: retain a durable observation
            # only after complete physical/source equality. A retained report
            # never substitutes for this request's current source checks.
            self.retain_install(cut, body['block'], result)
        try:
            cut._participant_fences()
            self.sources.check(cut)
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR:
                raise
            cut = self.fleet.reads.cut(deadline=deadline, cancel=cancel)
            require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
            require(self.sources.head(cut, body['block']).raw == head.raw, D.REFUSED_PREDECESSOR)
            cut._participant_fences()
            self.sources.check(cut)
            result['source_head_cid'] = cut.head_cid
        self.fleet.learner._check()
        budget.check()
        if op == 'NativeStateInstalled':
            # The durable report survives a rank replacement. The resident
            # that supplied its readback only exists on this MAC generation.
            with budget.locked(self.fleet.journal.lock):
                cut._check_current()
                self.fleet.native_owner_readback = (
                    cancel, body['block'], result['head_digest'], result['state_digest'])
        return result

    def retain_install(self, cut, block, result, *, initial=False):
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        budget = cut.budget
        db = self.fleet.journal.db
        table = 'trainer_native_initial_install' if initial else 'trainer_native_state_install'
        def _check_cut():
            nonlocal cut
            try:
                cut._participant_fences()
                self.sources.check(cut)
            except DynError as exc:
                if exc.status != D.HEAD_BELOW_FLOOR:
                    raise
                fresh = self.fleet.reads.cut(deadline=budget.deadline, cancel=budget.cancel)
                require(S.RUN_OBJECTS.encode(fresh._run) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
                require(ids.sha256(self.sources.head(fresh, block).raw) == result['head_digest'],
                        D.REFUSED_PREDECESSOR)
                fresh._participant_fences()
                self.sources.check(fresh)
                cut = fresh
        with budget.locked(self.fleet._lock), budget.locked(self.fleet.journal.lock), _bounded_statements(
                db, budget.deadline, budget.cancel) as execute:
            # A second connection may still own SQLite's writer. Check the
            # current accepted source after acquiring it and again before commit.
            execute('BEGIN IMMEDIATE')
            try:
                _check_cut()
                self.fleet.learner._check()
                execute(f'CREATE TABLE IF NOT EXISTS {table} '
                        '(block INTEGER NOT NULL, head_digest BLOB NOT NULL, state_digest BLOB NOT NULL, '
                        'report BLOB NOT NULL, PRIMARY KEY(block,head_digest))')
                old = execute(f'SELECT state_digest,report FROM {table} '
                              'WHERE block=? AND head_digest=?', (block, result['head_digest'])).fetchone()
                if old is None:
                    count, = execute(f'SELECT COUNT(*) FROM {table}').fetchone()
                    require(count < self.run['replay_window_keys'], D.REFUSED_LIMIT,
                            'retain original native install observations within the signed replay cap')
                    execute(f'INSERT INTO {table} VALUES (?,?,?,?)',
                            (block, result['head_digest'], result['state_digest'], cbor.encode(result)))
                else:
                    previous = cbor.decode(old[1])
                    require(old[0] == result['state_digest'] and set(previous) == set(result) and
                            all(previous[k] == result[k] for k in ('state_digest','rank_digests','head_digest')) and
                            ids.is_cid(previous['source_head_cid']), D.PAYLOAD_FORK)
                _check_cut()
                self.fleet.learner._check()
                execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
