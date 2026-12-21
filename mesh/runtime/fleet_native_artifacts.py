"""Accepted native export reads over the existing generation MAC channel.

This is a local preparation format. It is not a new signed domain, a class
qualification, a publication receipt, or a replacement for E/I installation.
The accepted head must declare exactly one export for the selected subject.
All payloads are content addressed; reads are bounded slices, never paths.
"""
from collections import OrderedDict
from threading import RLock
from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


RECORD = 'native-rank-export-v1'
SLICE_BYTES = 512 << 10
ROOT_BYTES = (1 << 20)-(16 << 10)
OPERATIONS = frozenset(('NativeSource', 'NativeSourceRead'))
PAYLOAD_BYTES_V2 = 16 << 20
import threading as _threading
_PREFETCH_INIT_LOCK = _threading.Lock()
_INDEX_CACHE, _INDEX_LOCK = OrderedDict(), RLock()
_INDEX_CACHE_MAX = 128


def source_read_parallelism() -> int:
    """Export slices one rank reads at a time: 3, or the learner's own higher choice."""
    from mesh.participant import local_options
    return max(3, int(local_options.get('source_read_parallelism') or 0))


def payload_size(source, cid):
    value = source['payloads'][cid]
    return value if source['v'] == 1 else value[0]


def export_identity(value):
    """Validate the full typed manifest and project only its immutable binding fields."""
    require(type(value) is dict and set(value) == {
        'v', 'binding', 'participant_id', 'incarnation', 'capacity_class',
        'shape_cid', 'recipe_cid', 'descriptor'} |
        ({'payload_index'} if value.get('v') == 3 else {'payloads'}) |
        ({'object_index_cid'} if value.get('v') in (2,3) else set()), D.REFUSED_BINDING)
    require(type(value['v']) is int and value['v'] in (1, 2, 3) and
        type(value['participant_id']) is str and ids.is_hex64(value['participant_id']) and
        type(value['incarnation']) is int and value['incarnation'] > 0 and
        type(value['binding']) is dict and set(value['binding']) == {'run_genesis_id','run_id','lineage_id'}
        and all(type(part) is str for part in value['binding'].values())
        and ids.is_cid(value['shape_cid']) and ids.is_cid(value['recipe_cid']), D.REFUSED_BINDING)
    require(type(value['capacity_class']) is str and value['capacity_class'] in S.PRODUCTION_CLASSES
            and type(value['descriptor']) is dict, D.REFUSED_BINDING)
    if value['v'] == 3:
        from mesh.runtime.fleet_native_payloads import index
        index(value['payload_index'])
    else:
        require(type(value['payloads']) is dict,D.REFUSED_BINDING)
    for cid, item in value.get('payloads',{}).items():
        require(ids.is_cid(cid), D.REFUSED_BINDING)
        if value['v'] == 1:
            require(type(item) is int and 0 < item <= 8 << 20, D.REFUSED_BINDING)
        else:
            require(type(item) is tuple and len(item) == 2 and type(item[0]) is int and
                0 < item[0] <= PAYLOAD_BYTES_V2 and ids.is_cid(item[1]), D.REFUSED_BINDING)
    if value['v'] in (2,3):
        require(ids.is_cid(value['object_index_cid']),D.REFUSED_BINDING)
    return (value['v'], tuple(S.binding_of(value['binding']).values()), value['shape_cid'], value['recipe_cid'],
            value['participant_id'], value['incarnation'], value['capacity_class'])


def check_identity(identity, run, participant_id, incarnation, capacity_class, *, allow_class_template=False):
    if allow_class_template and (identity[4], identity[5]) == ('0' * 64, 1):
        require(
            identity[1:4] == (tuple(S.binding_of(run).values()), run['model']['shape_cid'], run['model']['recipe_cid'])
            and identity[6] == capacity_class,
            D.REFUSED_BINDING,
        )
        return
    expected_inc = identity[5] if (
        (S.legacy_trunk_home_enabled(run) or 'canon_corpus' in run) and incarnation > 1 and identity[5] == 1
    ) else incarnation
    require(identity[1:] == (tuple(S.binding_of(run).values()), run['model']['shape_cid'],
            run['model']['recipe_cid'], participant_id, expected_inc, capacity_class), D.REFUSED_BINDING)


def validate_export(value, *, run, participant_id, incarnation, capacity_class, allow_class_template=False):
    check_identity(export_identity(value), run, participant_id, incarnation, capacity_class,
                   allow_class_template=allow_class_template)
    return value


def source_slice(cut, source, body, *, prefetch=None, await_prefetch=None):
    """Original bounded payload reader; callers authenticate source/subject first."""
    from mesh.runtime.fleet_native_payloads import table
    metadata = source['payload_index'] if source['v'] == 3 else None
    is_metadata = metadata is not None and body.get('cid') == metadata['cid']
    payloads = {} if is_metadata else table(source,cut.blob)
    require(type(body) is dict and set(body) == {'source', 'cid', 'offset'} and
        (is_metadata or body['cid'] in payloads) and
        type(body['offset']) is int and 0 <= body['offset'] <
        (metadata['size'] if is_metadata else
         (payloads[body['cid']] if source['v'] == 1 else payloads[body['cid']][0])),
        D.REFUSED_BINDING)
    offset = body['offset']
    size = metadata['size'] if is_metadata else (
        payloads[body['cid']] if source['v'] == 1 else payloads[body['cid']][0])
    if source['v'] == 1:
        payload = cut.blob(body['cid'])
        require(ids.cid(payload) == body['cid'] and len(payload) == size, D.REFUSED_DIGEST)
        chunk = payload[offset:offset+SLICE_BYTES]
    else:
        require(offset % SLICE_BYTES == 0, D.REFUSED_BINDING)
        if is_metadata:
            index = dict(metadata, parts=list(metadata['parts']))
        else:
            index_cid = payloads[body['cid']][1]
            with _INDEX_LOCK:
                index = _INDEX_CACHE.get(index_cid)
                if index is not None:
                    _INDEX_CACHE.move_to_end(index_cid)
            if index is None:
                index_raw = cut.blob(index_cid)
                require(ids.cid(index_raw) == index_cid, D.REFUSED_DIGEST)
                index = cbor.decode(index_raw)
                with _INDEX_LOCK:
                    _INDEX_CACHE[index_cid] = index
                    _INDEX_CACHE.move_to_end(index_cid)
                    while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
                        _INDEX_CACHE.popitem(last=False)
        require(type(index) is dict and set(index) == {'v','cid','size','parts'} and
            type(index['v']) is int and index['v'] == 1 and
            index['cid'] == body['cid'] and index['size'] == size and
            type(index['parts']) is list and
            len(index['parts']) == (size+SLICE_BYTES-1)//SLICE_BYTES and
            all(ids.is_cid(p) for p in index['parts']), D.REFUSED_BINDING)
        part_idx = offset // SLICE_BYTES
        if prefetch is not None and part_idx + 1 < len(index['parts']):
            prefetch(cut, index['parts'][part_idx + 1 : part_idx + 1 + max(8, source_read_parallelism())])
        if await_prefetch is not None:
            # A part an earlier slice's prefetch is still fetching is taken from the cache when it
            # lands, instead of being fetched a second time beside it (same bytes, same checks).
            await_prefetch(cut, index['parts'][part_idx])
        chunk = cut.blob(index['parts'][part_idx])
        require(len(chunk) == min(SLICE_BYTES, size-offset), D.REFUSED_DIGEST)
    result = dict(cid=body['cid'], offset=offset, size=size, raw=chunk, source=body['source'])
    return result


def accepted_source(cut, *, run_object, participant_id, incarnation, admission_reader=None, tier_admit_bytes=None):
    run = cut._run
    require(S.RUN_OBJECTS.encode(run) == S.RUN_OBJECTS.encode(run_object), D.WRONG_RUN)
    from mesh.control import learner_tier as _LT, open_admission as _OA
    if tier_admit_bytes is not None and _LT.is_enabled(run):
        tier_admit = _OA.verify_admission_record(
            bytes(tier_admit_bytes),
            run_object=run,
            participant_id=participant_id,
            incarnation=incarnation,
            now_ms=cut._head.get('time_unix_ms'),
        )
        member = {
            'participant_id': participant_id,
            'incarnation': incarnation,
            'status': 'live',
            'capacity_class': str(tier_admit['capacity_class']),
            'node_pubkey': bytes(tier_admit['node_pubkey']),
        }
    elif _OA.is_enabled(run) and _OA.light_heads_enabled(run):
        tier_admit = None
        _reader = admission_reader if admission_reader is not None else getattr(cut, '_open_admission_reader', None)
        require(_reader is not None, D.REFUSED_AUTH, 'open admission reader required under light heads')
        _rec, _ = _reader.verify_participant(
            participant_id,
            incarnation,
            now_ms=cut._head.get('time_unix_ms'),
        )
        member = {
            'participant_id': participant_id,
            'incarnation': incarnation,
            'status': 'live',
            'capacity_class': str(_rec['capacity_class']),
            'node_pubkey': bytes(_rec['node_pubkey']),
        }
    else:
        tier_admit = None
        member = cut.current_participant(participant_id).value
        require((member['incarnation'], member['status']) == (incarnation, 'live'), D.REFUSED_AUTH)
    bundle = S.HEAD_BUNDLE.decode(cut.blob(cut._head['head_bundle_cid']))
    dependencies = cbor.decode(cut.blob(bundle['dependency_vector_cid']))
    S.dependency_vector_bytes(dependencies)
    subject = participant_id, incarnation
    rejoin_genesis = (participant_id, 1) if ((S.legacy_trunk_home_enabled(run) or 'canon_corpus' in run) and incarnation > 1) else None
    candidates = []
    rejoin_candidates = []
    declared = {entry['cid'] for entry in dependencies if entry['record'] == RECORD}
    registered = run['execution_profile'] == 'production' or 'native_exports_cid' in run
    expected = []
    rejoin_expected = []
    if registered:
        from mesh.runtime.fleet_native_registry import roots, class_template_roots
        # Each root is still fetched by CID and validated against the signed
        # inventory, including roots belonging to other participants. Join
        # these same immutable bytes to the accepted dependency vector.
        for entry, value, raw in roots(run, cut.blob, decode_for=subject):
            cid = entry['cid']
            if (entry['participant_id'], entry['incarnation']) == subject:
                expected.append(cid)
                if cid in declared:
                    require(entry['capacity_class'] == member['capacity_class'], D.REFUSED_BINDING)
                    candidates.append((cid, raw, value))
            elif rejoin_genesis is not None and (entry['participant_id'], entry['incarnation']) == rejoin_genesis:
                rejoin_expected.append(cid)
                if cid in declared:
                    require(entry['capacity_class'] == member['capacity_class'], D.REFUSED_BINDING)
                    rejoin_candidates.append((cid, raw, value))
            declared.discard(cid)
    if not candidates and rejoin_candidates:
        # Re-decode genesis root value when roots() skipped decoding for non-exact subject.
        resolved = []
        for cid, raw, value in rejoin_candidates:
            if value is None:
                value = unpack(raw)
                validate_export(value, run=run, participant_id=participant_id, incarnation=incarnation,
                                capacity_class=member['capacity_class'])
            resolved.append((cid, raw, value))
        candidates = resolved
        expected = rejoin_expected
    # Open admission: if subject is not sealed in genesis exports, verify a valid
    # validator-signed admission record (non-expired, non-revoked) and bind to
    # the signed class-scoped non-owner template export pinned in native_exports_cid.
    if registered and not candidates:
        from mesh.control import open_admission as OA
        if OA.is_enabled(run):
            if tier_admit is None:
                reader = admission_reader if admission_reader is not None else getattr(cut, '_open_admission_reader', None)
                require(reader is not None, D.REFUSED_CAPACITY, 'open admission reader unavailable for non-genesis subject')
                _admit_rec, _admit_raw = reader.verify_participant(
                    participant_id,
                    incarnation,
                    capacity_class=member['capacity_class'],
                    node_pubkey=member.get('node_pubkey'),
                    now_ms=cut._head.get('time_unix_ms'),
                )
            for entry, value, raw in class_template_roots(run, cut.blob, capacity_class=member['capacity_class']):
                cid = entry['cid']
                expected.append(cid)
                if cid in declared:
                    candidates.append((cid, raw, value))
                declared.discard(cid)
    # Extra head dependencies can contain another export for the subject.
    # Inspect them even when the signed inventory already supplied a match.
    for cid in declared:
        raw = cut.blob(cid)
        require(type(raw) is bytes and len(raw) <= ROOT_BYTES, D.REFUSED_LIMIT)
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        value = unpack(raw)
        require(type(value) is dict, D.REFUSED_BINDING)
        if (value.get('participant_id'), value.get('incarnation')) == subject:
            validate_export(value, run=run, participant_id=participant_id, incarnation=incarnation,
                            capacity_class=member['capacity_class'])
            candidates.append((cid, raw, value))
    require(len(candidates) == 1, D.RETRY_UNAVAILABLE,
            'one independently accepted native export required for this subject')
    if registered:
        require(expected == [candidates[0][0]], D.REFUSED_RECEIPT,
                'native source differs from the signed initializer inventory')
    cut._participant_fences()
    cut._check_current()
    return candidates[0]


class SupervisorNativeArtifacts:
    """Pure source reads using the supervisor's original accepted-cut reader."""
    def __init__(self, fleet):
        self.fleet = fleet

    def _tier_admit_bytes(self):
        learner = self.fleet.learner
        provider = getattr(learner, '_learner_proof_provider', None)
        if not callable(provider):
            return None
        proof = provider()
        if not proof:
            return None
        from mesh.wire import cbor as _cbor
        doc = _cbor.decode(proof)
        raw = doc.get('admission_record_bytes') if isinstance(doc, dict) else None
        return bytes(raw) if isinstance(raw, (bytes, bytearray)) and raw else None

    def _source(self, cut):
        learner = self.fleet.learner
        return accepted_source(cut, run_object=learner.run_object,
            participant_id=learner.pid, incarnation=learner.inc,
            tier_admit_bytes=self._tier_admit_bytes())

    def request(self, op, body, *, deadline, cancel):
        import time as _time
        from mesh.wire.status import DynError
        require(op in OPERATIONS, D.REFUSED_BINDING)
        budget = ReadBudget(deadline, cancel)
        attempt = 0
        while True:
            budget.check()
            self.fleet.learner._check()
            try:
                return self._request_once(op, body, budget=budget, deadline=deadline, cancel=cancel)
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                    raise
                try:
                    self.fleet._native_source_cache = None
                except Exception:
                    pass
                attempt += 1
                remaining = deadline - _time.monotonic()
                if remaining <= 0.05 or attempt >= 60 or (cancel is not None and cancel.is_set()):
                    raise
                wait_s = min(0.1, max(0.01, remaining - 0.02))
                _time.sleep(wait_s)
                budget.check()

    def _cut_and_source(self, op, *, deadline, cancel):
        import threading
        reads = self.fleet.reads
        learner = self.fleet.learner
        key = (learner.pid, learner.inc)
        def try_cached():
            cache = getattr(self.fleet, '_native_source_cache', None)
            if op == 'NativeSourceRead' and callable(getattr(reads, 'rebind_cut', None)) and cache is not None:
                cached_key, cached_cut, cached_src = cache
                if cached_key == key:
                    cur = reads.keeper.current()
                    if cur is not None and cur.head_cid == cached_cut.head_cid:
                        cut = reads.rebind_cut(cached_cut, deadline=deadline, cancel=cancel)
                        if cut.head_cid == cached_cut.head_cid:
                            return cut, cached_src[0], cached_src[1], cached_src[2]
            return None
        hit = try_cached()
        if hit is not None:
            return hit
        lock = getattr(self.fleet, '_native_source_lock', None)
        if lock is None:
            lock = threading.Lock()
            try:
                self.fleet._native_source_lock = lock
            except Exception:
                pass
        with lock:
            hit = try_cached()
            if hit is not None:
                return hit
            cut = reads.cut(deadline=deadline, cancel=cancel)
            cid, raw, source = self._source(cut)
            getattr(reads, 'note_export_root', lambda _cid: None)(cid)  # learner-local cache upkeep only
            try:
                self.fleet._native_source_cache = (key, cut, (cid, raw, source))
            except Exception:
                pass
            return cut, cid, raw, source

    def _export_scope(self):
        """The reads object's export scope (learner-local mirror and cache), or a no-op."""
        import contextlib
        scope = getattr(getattr(self.fleet, 'reads', None), 'export_read_scope', None)
        return scope() if callable(scope) else contextlib.nullcontext()

    def _prefetch_parts(self, cut, part_cids):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        fetch = getattr(cut, '_fetch', None)
        cache = getattr(cut, 'cache', None)
        if not callable(fetch) or cache is None or not hasattr(cache, '_items'):
            return
        fleet = self.fleet
        lock = getattr(fleet, '_prefetch_lock', None)
        if lock is None:
            with _PREFETCH_INIT_LOCK:
                lock = getattr(fleet, '_prefetch_lock', None)
                if lock is None:
                    lock = threading.Lock()
                    try:
                        fleet._prefetch_lock = lock
                        fleet._prefetch_inflight = set()
                        fleet._prefetch_pool = ThreadPoolExecutor(max_workers=max(8, source_read_parallelism()), thread_name_prefix='native-prefetch')
                    except Exception:
                        return
        inflight = getattr(fleet, '_prefetch_inflight', None)
        pool = getattr(fleet, '_prefetch_pool', None)
        if inflight is None or pool is None:
            return
        limit = getattr(cut, '_limit', 1 << 20)
        budget = cut.budget
        to_fetch = []
        with lock:
            if len(inflight) >= max(10, source_read_parallelism() + 2):
                return
            for pcid in part_cids:
                if len(inflight) >= max(10, source_read_parallelism() + 2):
                    break
                if pcid in inflight or pcid in cache._items:
                    continue
                inflight.add(pcid)
                to_fetch.append(pcid)
        for pcid in to_fetch:
            def _run(cid=pcid):
                try:
                    if budget.cancel is not None and budget.cancel.is_set():
                        return
                    if time.monotonic() >= budget.deadline:
                        return
                    with self._export_scope():
                        cache.get(cid, fetch, budget, limit=limit)
                except Exception:
                    pass
                finally:
                    with lock:
                        inflight.discard(cid)
            try:
                pool.submit(_run)
            except Exception:
                with lock:
                    inflight.discard(pcid)

    def _await_prefetch(self, cut, cid):
        """Wait, within the read's own budget and at most 30 s, while ``cid`` is being prefetched.

        The read that follows goes through the same cache and the same CID check either way; when the
        wait ends early (deadline, cancel, a prefetch that failed) the read fetches the part itself, as
        it always did.
        """
        import time
        if getattr(getattr(cut, 'cache', None), 'single_flight', False):
            # The learner chose the cache's own rule (local option export_read_single_flight): there
            # the second reader of a content id waits for the first, whoever the two are. One rule
            # waits for a part in flight, not two: this one stands back.
            return
        fleet = self.fleet
        lock = getattr(fleet, '_prefetch_lock', None)
        inflight = getattr(fleet, '_prefetch_inflight', None)
        if lock is None or inflight is None:
            return
        budget = cut.budget
        end = min(budget.deadline, time.monotonic() + 30.0)
        while time.monotonic() < end:
            with lock:
                if cid not in inflight:
                    return
            if budget.cancel is not None and budget.cancel.is_set():
                return
            time.sleep(0.002)

    def _request_once(self, op, body, *, budget, deadline, cancel):
        cut, cid, raw, source = self._cut_and_source(op, deadline=deadline, cancel=cancel)
        if op == 'NativeSource':
            require(body == {}, D.REFUSED_BINDING)
            # Small root only. Large tensors, optimizer and expert rows are
            # fetched through independently hashed payloads below.
            require(len(raw) <= ROOT_BYTES, D.REFUSED_LIMIT)
            result = dict(cid=cid, raw=raw, source_head_cid=cut.head_cid)
            if source.get('participant_id') == '0' * 64:
                tier_admit_raw = self._tier_admit_bytes()
                if tier_admit_raw is not None:
                    from mesh.control import open_admission as _OA
                    learner = self.fleet.learner
                    _OA.verify_admission_record(
                        tier_admit_raw,
                        run_object=learner.run_object,
                        participant_id=learner.pid,
                        incarnation=learner.inc,
                        now_ms=cut._head.get('time_unix_ms'),
                    )
                    result['open_admission_record'] = tier_admit_raw
                else:
                    reader = getattr(cut, '_open_admission_reader', None)
                    require(reader is not None, D.REFUSED_CAPACITY, 'open admission reader unavailable for class template')
                    learner = self.fleet.learner
                    _admit_rec, admit_raw = reader.verify_participant(
                        learner.pid,
                        learner.inc,
                        now_ms=cut._head.get('time_unix_ms'),
                    )
                    result['open_admission_record'] = admit_raw
        elif type(body) is dict and type(body.get('v')) is int and body['v'] == 7:
            from mesh.runtime.fleet_native_opening_numerical import checkpoint_source
            result = checkpoint_source(cut, cid, source, body)
        elif type(body) is dict and type(body.get('v')) is int and body['v'] == 6:
            from mesh.runtime.native_trunk_retention import learner_source
            result = learner_source(cut, cid, body)
            if 'frag' in result:
                require(self.fleet.native_trunk_receiver is not None, D.RETRY_UNAVAILABLE)
                self.fleet.native_trunk_receiver.read(cut, result, budget)
        elif type(body) is dict and type(body.get('v')) is int and body['v'] == 5:
            from mesh.runtime.native_trunk_retention import committed_effect
            result = committed_effect(cut, cid, body)
        elif type(body) is dict and type(body.get('v')) is int and body['v'] == 4:
            from mesh.runtime.fleet_native_trunk import layout_slice
            result = layout_slice(cut, cid, body)
        elif type(body) is dict and 'v' in body:
            from mesh.runtime.fleet_native_source_groups import slices, indexes
            require(body.get('source') == cid,D.REFUSED_BINDING)
            result = (indexes if type(body['v']) is int and body['v'] == 3 else slices)(
                cut,source,body,boundary=budget.check)
        else:
            require(type(body) is dict and set(body) == {'source','cid','offset'} and
                    ids.is_cid(body['cid']) and type(body['offset']) is int, D.REFUSED_BINDING)
            require(body['source'] == cid, D.REFUSED_BINDING)
            with self._export_scope():
                result = source_slice(cut, source, body, prefetch=self._prefetch_parts,
                                      await_prefetch=self._await_prefetch)
        cut._participant_fences()
        cut._check_current()
        budget.check()
        return result


class RankNativeArtifacts:
    """No URL/path/plugin selection and no credential crosses this boundary."""
    def __init__(self, client, inputs, capacity_class):
        self.client = client
        self._bridge_slots = _threading.BoundedSemaphore(source_read_parallelism())
        self.run = S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(inputs.run_object))
        delivery = client.request('NativeSource', {})
        allowed_keys = {'cid', 'raw', 'source_head_cid'}
        require(type(delivery) is dict and allowed_keys <= set(delivery)
            and set(delivery) <= (allowed_keys | {'open_admission_record'}) and
            type(delivery['raw']) is bytes and len(delivery['raw']) <= ROOT_BYTES and
            ids.is_cid(delivery['source_head_cid']) and ids.cid(delivery['raw']) == delivery['cid'],
            D.REFUSED_DIGEST)
        self.cid = delivery['cid']
        unpacked = unpack(delivery['raw'])
        self.open_admission_record = None
        self.is_class_template = False
        if type(unpacked) is dict and unpacked.get('participant_id') == '0' * 64:
            from mesh.control import open_admission as OA
            admit_raw = delivery.get('open_admission_record')
            require(OA.is_enabled(inputs.run_object) and type(admit_raw) is bytes,
                    D.REFUSED_CAPACITY, 'class template export requires validator-signed admission record')
            self.open_admission_record = OA.verify_admission_record(
                admit_raw,
                run_object=inputs.run_object,
                participant_id=inputs.participant_id,
                incarnation=inputs.incarnation,
                capacity_class=capacity_class,
            )
            self.is_class_template = True
            self.value = validate_export(unpacked, run=inputs.run_object,
                participant_id=inputs.participant_id, incarnation=inputs.incarnation,
                capacity_class=capacity_class, allow_class_template=True)
        else:
            self.value = validate_export(unpacked, run=inputs.run_object,
                participant_id=inputs.participant_id, incarnation=inputs.incarnation,
                capacity_class=capacity_class)
        if self.value['v'] == 3:
            from mesh.runtime.fleet_native_payloads import decode
            metadata = self.value['payload_index']
            payloads = decode(self._read(metadata['cid'],metadata['size']),metadata)
            self.value = dict(self.value,payloads=payloads)

    def read(self, cid):
        require(cid in self.value['payloads'], D.REFUSED_BINDING)
        size = payload_size(self.value, cid)
        # Native exporters must chunk their state. Refuse a descriptor asking
        # the rank to assemble an unbounded host copy before device admission.
        require(size <= (8 << 20 if self.value['v'] == 1 else PAYLOAD_BYTES_V2),
                D.REFUSED_LIMIT, 'native export payload must be chunked')
        return self._read(cid,size)

    def _read_slice(self, cid, size, offset):
        from mesh.wire.status import DynError
        require(not self.client.endpoint.cancel.is_set(), D.REVOKED)
        slots = getattr(self, '_bridge_slots', None)
        if slots is None:
            with _PREFETCH_INIT_LOCK:
                slots = getattr(self, '_bridge_slots', None)
                if slots is None:
                    slots = self._bridge_slots = _threading.BoundedSemaphore(source_read_parallelism())
        reply = None
        for attempt in range(8):
            try:
                with slots:
                    reply = self.client.request('NativeSourceRead', dict(source=self.cid, cid=cid, offset=offset))
                break
            except DynError as exc:
                if (exc.status not in (D.REFUSED_DEADLINE, D.RETRY_UNAVAILABLE, D.REFUSED_LIMIT, D.HEAD_BELOW_FLOOR)
                        or self.client.endpoint.cancel.is_set()
                        or attempt >= 7):
                    raise
                if exc.status == D.REFUSED_LIMIT:
                    self.client.endpoint.cancel.wait(0.02)
        require(type(reply) is dict and set(reply) == {'source', 'cid', 'offset', 'size', 'raw'} and
            (reply['source'], reply['cid'], reply['offset'], reply['size']) ==
            (self.cid, cid, offset, size) and type(reply['raw']) is bytes and
            len(reply['raw']) == min(SLICE_BYTES, size-offset), D.REFUSED_BINDING)
        return reply['raw']

    def _read(self, cid, size):
        from concurrent.futures import ThreadPoolExecutor
        from mesh.node_supervisor.rank_bridge import RankClient
        offsets = list(range(0, size, SLICE_BYTES))
        if len(offsets) > 1 and (isinstance(self.client, RankClient) or type(self.client).__name__ == 'RankClient'):
            pool = getattr(self, '_slice_pool', None)
            if pool is None:
                with _PREFETCH_INIT_LOCK:
                    pool = getattr(self, '_slice_pool', None)
                    if pool is None:
                        pool = self._slice_pool = ThreadPoolExecutor(max_workers=source_read_parallelism(), thread_name_prefix='native-slice')
            futures = [pool.submit(self._read_slice, cid, size, off) for off in offsets]
            try:
                parts = [fut.result() for fut in futures]
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
        else:
            parts = [self._read_slice(cid, size, off) for off in offsets]
        raw = b''.join(parts)
        require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    def read_value(self, cid):
        return unpack(self.read(cid))

    def read_many(self, cids):
        from mesh.runtime.fleet_native_source_groups import read_many
        return read_many(self,cids)

    def indexes(self, cids):
        from mesh.runtime.fleet_native_source_groups import read_indexes
        return read_indexes(self,cids)
