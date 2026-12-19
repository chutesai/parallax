"""Installed native read of one independently selected canonical FAA state."""
from collections.abc import Mapping
import os
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_faa_read import read_exact, verify_copies
from mesh.runtime.fleet_proofs import FaaSnapshot
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATION = 'NativeFaaSnapshot'
TARGET = 'NativeFaaTarget'
PROGRESS_LOG_INTERVAL_S = 15.0
FAA_TARGET_REFRESH_S = 60.0


def _faa_target_cache_enabled() -> bool:
    return os.environ.get('MESH_FAA_TARGET_CACHE', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _replicas(cut, record):
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    copies = cut.record('services', f"receipt/faa/{record['name']}/{record['version']}", RECEIPT_SET).value
    candidates = {entry['peer_id'] for entry in cut._relay_candidates()['entries']}
    peers = [peer for peer in copies['replica_ids'] if peer in candidates]
    require(bool(peers), D.NOT_IN_RELAY_SET)
    return peers


def _replica(cut, record):
    return _replicas(cut, record)[0]


def settlement(cut, row, outcome_row, metadata=None):
    """Check the original T25 retention object and its accepted operation receipt."""
    from mesh.runtime.faa_retention import verify
    name = row.value['name']
    root = cut.record('services', 'root/faa/'+name, S.RETENTION_ROOT).value
    raw = cut.blob(root['cid'])
    value = cbor.decode(raw)
    require(type(value) is dict and value.get('record') == row.raw and value.get('outcome') == outcome_row.raw,
            D.REFUSED_RECEIPT)
    verify(value, binding=cut.binding, read=lambda key,schema:cut.record('services', key, schema).raw,
           metadata=metadata, control_key=lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid))


def accepted_version(cut, row, name, *, metadata=None):
    """Authenticate the original T25, cohort, proposal and parent at the caller's pinned cut."""
    record = row.value
    require(S.binding_of(record) == cut.binding and record['name'] == name
            and record['settlement'] == 'canonical', D.REFUSED_BINDING)
    version = record['version']
    outcome_row = cut.record('services', f'faa-outcome/{name}/{version}', S.FAA_OUTCOME_V2)
    outcome = outcome_row.value
    settlement(cut, row, outcome_row, metadata)
    require(S.binding_of(outcome) == cut.binding and all(outcome[k] == record[k] for k in
            ('name', 'version', 'round', 'cohort_digest', 'proposal_cid', 'proposal_digest',
             'source_cid', 'dependencies', 'accepted_set_cid', 'accepted_set_digest',
             'accepted_count', 'settlement')), D.REFUSED_RECEIPT)
    from mesh.runtime.indexer_faa_authority import _entries
    accepted = _entries(cut.blob, record['accepted_set_cid'], record['accepted_set_digest'], record['accepted_count'])
    excluded = _entries(cut.blob, outcome['excluded_set_cid'], outcome['excluded_set_digest'], outcome['excluded_count'])
    require(ids.sha256(cbor.encode(dict(accepted=accepted, excluded=excluded))) == record['cohort_digest'],
            D.REFUSED_DIGEST)
    proposal = cut.blob(record['proposal_cid'])
    require(ids.sha256(proposal) == record['proposal_digest'], D.REFUSED_DIGEST)
    parent = S.validate_faa_parent(cbor.decode(cut.blob(record['source_cid'])), binding=cut.binding,
                                   name=name, version=version, term=record['term'])
    if version == 0:
        from mesh.runtime.faa_retention import initial_proposal
        initial_proposal(cbor.decode(proposal), record=record, binding=cut.binding)
        require('base' not in record and parent['run_object_cid'] == cut._head['run_object_cid']
                and parent['seed_cid'] == record['state_cid'] and parent['seed_digest'] == record['state_digest']
                and not accepted and not excluded, D.REFUSED_PREDECESSOR)
    else:
        require(record.get('base') == parent['version'] and parent['settlement'] == 'canonical',
                D.REFUSED_PREDECESSOR)
    return parent


def receiver_current(fleet, cut, peers, budget, *, exact=True):
    pid, inc = fleet.learner.pid, fleet.learner.inc
    from mesh.runtime.fleet_native_window import reader_for
    from mesh.identity.owner_capability import verify_data_capability
    fleet.learner._check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    reader = reader_for(fleet, cut)
    qualification, _ = verify_data_capability(cut, trust=reader.trust, subject=reader.subject,
        join_certificate=reader.join_certificate)
    require((cut.participant_id, cut.incarnation, reader.subject.node_pubkey) ==
            (pid, inc, fleet.learner.identity.node_pubkey), D.REFUSED_AUTH)
    evidence = envelope.open_envelope(qualification.sources.evidence_raw)['_body']
    session = cut.session(pid, inc).value
    now = time.time_ns()//1_000_000
    require(int(session['lease_id']) > 0 and max(qualification.inputs.not_before_unix_ms,
            evidence['not_before_unix_ms']) <= now < min(session['fresh_until'],
            qualification.inputs.expiry_unix_ms, evidence['expiry_unix_ms']), D.REFUSED_AUTH)
    cut.current_relays(peers, exact=exact)
    cut._participant_fences()
    cut._check_current()
    budget.check()


def _targets(fleet, cut, names, budget):
    from mesh.runtime.fleet_faa_read import verify_commitments
    from mesh.wire.status import DynError
    rows, candidate_lists = {}, {}
    for name in names:
        row = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
        require(row.value['name'] == name and row.value['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
        rows[name] = row
        candidate_lists[name] = _replicas(cut, row.value)
    peers = {}
    verified_peers = set()
    for name in names:
        last_exc = None
        for peer in candidate_lists[name]:
            if peer in verified_peers:
                peers[name] = peer
                break
            try:
                receiver_current(fleet, cut, [peer], budget)
                verified_peers.add(peer)
                peers[name] = peer
                break
            except DynError as exc:
                if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                    raise
                last_exc = exc
        else:
            if last_exc is not None:
                raise last_exc
            require(False, D.NOT_IN_RELAY_SET)
    physical = list(dict.fromkeys(peers.values()))
    for name, row in rows.items():
        accepted_version(cut, row, name)
        verify_commitments(cut, row.value)
    receiver_current(fleet, cut, physical, budget)
    return {name: dict(name=name, source_head_cid=cut.head_cid, record_cid=ids.cid(row.raw), peer_id=peers[name])
            for name, row in rows.items()}


def request(fleet, body, *, deadline, cancel, discover=False):
    paged = 'native_faa_paging' in fleet.learner.run_object
    from mesh.control.native_faa_seed import NAMES
    paired = discover and type(body) is dict and body == {'names': list(NAMES)}
    if discover:
        require(paged, D.REFUSED_POLICY)
        if paired:
            require(fleet.learner.run_object.get('native_faa_backward', {}).get('v') == 3, D.REFUSED_POLICY)
        else:
            require(
                type(body) is dict
                and (
                    set(body) == {'name'}
                    or (
                        set(body) == {'name', 'poll_installed_cid'}
                        and ids.is_cid(body['poll_installed_cid'])
                    )
                ),
                D.REFUSED_BINDING,
            )
    else:
        fields = {'name', 'record_cid', 'source_head_cid', 'peer_id'}
        if type(body) is dict and 'predecessor' in body:
            require(paged and fleet.learner.run_object.get('native_faa_seed', {}).get('v') == 2
                    and ids.is_cid(body['predecessor']), D.REFUSED_POLICY)
            fields.add('predecessor')
        require(type(body) is dict and set(body) == (fields | {'index'} if paged else fields)
                and ids.is_cid(body['record_cid']) and ids.is_cid(body['source_head_cid'])
                and type(body['peer_id']) is bytes, D.REFUSED_BINDING)
    require(paired or body['name'] in NAMES, D.REFUSED_BINDING)
    budget = ReadBudget(deadline, cancel)
    budget.check()
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=deadline, cancel=cancel)
    if not discover:
        require(cut.head_cid == body['source_head_cid'], D.HEAD_BELOW_FLOOR)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object)
            and cut._run.get('execution_profile') == 'production'
            and S.is_native_owner_layout(cut._run), D.REFUSED_POLICY)
    if discover:
        poll_installed_cid = None if paired else body.get('poll_installed_cid')
        cache_allowed = (
            not paired
            and poll_installed_cid is not None
            and _faa_target_cache_enabled()
        )
        if cache_allowed:
            name = body['name']
            row = cut.record('services', 'faa/' + name, S.FAA_RECORD_V2)
            require(row.value['name'] == name and row.value['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
            rec_cid = ids.cid(row.raw)
            relay_set_cid = cut._head.get('relay_set_cid') if isinstance(getattr(cut, '_head', None), dict) else None
            cache = getattr(fleet, '_verified_faa_targets', None)
            cached = cache.get(name) if isinstance(cache, dict) else None
            if (
                rec_cid == poll_installed_cid
                and cached is not None
                and cached[0] == rec_cid
                and cached[2] == relay_set_cid
                and relay_set_cid is not None
                and (time.monotonic() - cached[3]) < FAA_TARGET_REFRESH_S
            ):
                cached_peer = cached[1]
                peers = _replicas(cut, row.value)
                rows_map = getattr(cut, '_rows', None)
                peer_fenced = (
                    isinstance(rows_map, Mapping)
                    and ('relays', '0', 'fence/relay/' + cached_peer.hex()) in rows_map
                )
                if cached_peer in peers and not peer_fenced:
                    session = cut.session(fleet.learner.pid, fleet.learner.inc).value
                    now_ms = time.time_ns() // 1_000_000
                    if int(session['lease_id']) > 0 and now_ms < session['fresh_until']:
                        cut._participant_fences()
                        cut._check_current()
                        budget.check()
                        return dict(
                            name=name,
                            source_head_cid=cut.head_cid,
                            record_cid=rec_cid,
                            peer_id=cached_peer,
                        )
        rows = _targets(fleet, cut, NAMES if paired else [body['name']], budget)
        if cache_allowed and rows[body['name']]['record_cid'] == poll_installed_cid:
            name = body['name']
            relay_set_cid = cut._head.get('relay_set_cid') if isinstance(getattr(cut, '_head', None), dict) else None
            if relay_set_cid is not None:
                cache = getattr(fleet, '_verified_faa_targets', None)
                if not isinstance(cache, dict):
                    try:
                        cache = {}
                        fleet._verified_faa_targets = cache
                    except Exception:
                        cache = None
                if cache is not None:
                    cache[name] = (rows[name]['record_cid'], rows[name]['peer_id'], relay_set_cid, time.monotonic())
        return rows if paired else rows[body['name']]
    name = body['name']
    row = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
    record = row.value
    require(record['name'] == name and record['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
    require(ids.cid(row.raw) == body['record_cid'], D.REFUSED_PREDECESSOR)
    peer = body['peer_id']
    index = body.get('index')
    if paged:
        require(type(index) is int and index >= 0, D.REFUSED_BINDING)
    v1_tail_page = (
        paged
        and index > 0
        and cut._run.get('native_initialization', {}).get('v') == 1
    )
    def current():
        receiver_current(fleet, cut, [peer], budget, exact=not v1_tail_page)

    if not v1_tail_page:
        current()
    header, raw = read_exact(fleet, cut, record, deadline=budget.deadline, cancel=cancel,
                             peer=body['peer_id'], page=index)
    if paged:
        from mesh.runtime.native_faa_pages import index_for, checked, PAGE
        from mesh.runtime.fleet_faa_read import verify_commitments
        descriptor_cid, descriptor = index_for(record, cut._run, cut.blob)
        require(index < len(descriptor['page_cids']) and ids.cid(raw) == descriptor['page_cids'][index]
                and checked(cbor.decode(raw), record, cut._run, PAGE)['index'] == index, D.REFUSED_DIGEST)
        verify_commitments(cut, record)
        reply = dict(index=descriptor, index_cid=descriptor_cid, page=raw)
    else:
        state = FaaSnapshot(name, raw)
        require((state.run_id, state.lineage_id, state.version) ==
                (cut.binding['run_id'], cut.binding['lineage_id'], record['version']), D.REFUSED_BINDING)
        verify_copies(cut, record, raw)
        reply = dict(raw=raw)
    parent = accepted_version(cut, row, name, metadata=header['metadata'])
    if 'predecessor' in body:
        require(record['version'] > 0 and record['source_cid'] == body['predecessor'],
                D.REFUSED_PREDECESSOR)
        reply['predecessor'] = S.FAA_RECORD_V2.encode(parent)
        require(ids.cid(reply['predecessor']) == body['predecessor'], D.REFUSED_DIGEST)
    reply.update(record=row.raw, metadata=header['metadata'], source_head_cid=cut.head_cid)
    require(len(cbor.encode(reply)) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    current()
    receiver = getattr(fleet, 'native_faa_receiver', None)
    if paged and record['version'] == 0 and receiver is not None:
        receiver.page(name, ids.cid(row.raw), cut.head_cid, index, len(descriptor['page_cids']), budget)
    return reply

def opening_state(fleet, cut, row):
    """Hydrate from an original certified replica, under the same opening cut and deadline."""
    name = row.value['name']
    return opening_states(fleet, cut, {name: row})[name]


def opening_states(fleet, cut, rows):
    """Read each canonical state from its own exact replica within one live proof."""
    from mesh.runtime.fleet_faa_read import verify_commitments
    targets = {}
    for name, row in rows.items():
        record = row.value
        require(name == record['name'], D.REFUSED_BINDING)
        accepted_version(cut, row, name)
        verify_commitments(cut, record)
        targets[name] = _replica(cut, record)
    peers = list(dict.fromkeys(targets.values()))
    cut.current_relays(peers, exact=True)
    states = {name: _replica_state(fleet, cut, row, targets[name]) for name, row in rows.items()}
    cut.current_relays(peers, exact=True)
    cut._check_current()
    page_cache = getattr(fleet, '_verified_faa_pages', None)
    if page_cache is not None:
        for row in rows.values():
            record = row.value
            page_cache.pop((record['name'], record['state_cid']), None)
    return states


def _replica_state(fleet, cut, row, peer):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    from mesh.runtime.native_faa_pages import assemble, index_for
    record = row.value
    _, descriptor = index_for(record, cut._run, cut.blob)
    page_cids = descriptor['page_cids']
    pages = {cid: i for i, cid in enumerate(page_cids)}
    page_cache = getattr(fleet, '_verified_faa_pages', None)
    cache_key = (record['name'], record['state_cid'])
    if page_cache is not None:
        cached = page_cache.setdefault(cache_key, {})
    else:
        cached = {}
    cache_lock = threading.Lock()
    verified_metas = set()

    def _check_meta_once(meta):
        with cache_lock:
            if meta in verified_metas:
                return
        accepted_version(cut, row, record['name'], metadata=meta)
        with cache_lock:
            verified_metas.add(meta)

    missing = []
    for cid in page_cids:
        entry = cached.get(cid)
        if not (isinstance(entry, tuple) and len(entry) == 2 and type(entry[0]) is bytes and ids.cid(entry[0]) == cid):
            missing.append(cid)

    if missing:
        stop_early = threading.Event()
        t0 = time.monotonic()
        last_log = t0
        fetched = 0
        fetched_bytes = 0
        total_missing = len(missing)

        def _fetch_one(cid):
            if stop_early.is_set():
                return 0
            header, raw = read_exact(
                fleet, cut, record,
                deadline=cut.budget.deadline,
                cancel=cut.budget.cancel,
                peer=peer,
                page=pages[cid],
            )
            require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
            _check_meta_once(header['metadata'])
            with cache_lock:
                cached[cid] = (raw, header['metadata'])
            return len(raw)

        def _maybe_log():
            nonlocal last_log
            now = time.monotonic()
            if fetched == total_missing or (now - last_log) >= PROGRESS_LOG_INTERVAL_S:
                dt = max(1e-3, now - t0)
                mib = fetched_bytes / (1024 * 1024)
                print(
                    f"NATIVE_FAA_OBSERVE name={record['name']} pages={fetched}/{total_missing} "
                    f"mib={mib:.2f} elapsed_s={dt:.1f} rate_mib_s={mib / dt:.2f}",
                    flush=True,
                )
                last_log = now

        if len(missing) == 1:
            fetched_bytes += int(_fetch_one(missing[0]) or 0)
            fetched += 1
            _maybe_log()
        else:
            first_exc = None
            workers = min(6, len(missing))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='faa-read') as pool:
                futs = [pool.submit(_fetch_one, cid) for cid in missing]
                for fut in as_completed(futs):
                    exc = fut.exception()
                    if exc is not None:
                        if first_exc is None:
                            first_exc = exc
                            stop_early.set()
                        continue
                    fetched += 1
                    fetched_bytes += int(fut.result() or 0)
                    _maybe_log()
            if first_exc is not None:
                raise first_exc

    def fetch(cid):
        if cid not in pages:
            return cut.blob(cid)
        entry = cached.get(cid)
        require(
            isinstance(entry, tuple) and len(entry) == 2 and type(entry[0]) is bytes and ids.cid(entry[0]) == cid,
            D.REFUSED_DIGEST,
        )
        raw_page, meta = entry
        _check_meta_once(meta)
        return raw_page

    raw = assemble(record, cut._run, fetch, boundary=cut._check_current)
    verify_copies(cut, record, raw)
    return raw


def rank_state(fleet, query, *, deadline):
    return rank_version(fleet, query, deadline=deadline)[1]


def rank_version(fleet, query, *, deadline, predecessor=None):
    """Read one current canonical state from its exact peer through the installed rank MAC."""
    from mesh.runtime.native_faa_pages import INDEX, PAGE, checked
    from mesh.control.native_faa_paging import PAGE_BYTES
    from mesh.wire.status import DynError
    budget = ReadBudget(deadline, fleet.client.endpoint.cancel)
    budget.check()
    paged = 'native_faa_paging' in fleet.run
    active_query = dict(query)

    def refresh_query():
        nonlocal active_query
        if predecessor is not None or fleet.run.get('native_initialization', {}).get('v') != 1:
            return False
        while True:
            budget.check()
            try:
                refreshed = fleet.client.request(TARGET, dict(name=active_query['name']), deadline=deadline)
            except DynError as exc:
                if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    raise
                if fleet.client.endpoint.cancel.wait(0.15):
                    raise DynError(D.REVOKED) from None
                continue
            require(
                type(refreshed) is dict
                and refreshed.get('name') == active_query['name']
                and ids.is_cid(refreshed.get('source_head_cid'))
                and ids.is_cid(refreshed.get('record_cid'))
                and type(refreshed.get('peer_id')) is bytes,
                D.REFUSED_BINDING,
            )
            if refreshed['record_cid'] != active_query['record_cid']:
                return False
            active_query = refreshed
            return True

    def get(index):
        while True:
            budget.check()
            body = dict(active_query, index=index) if paged else dict(active_query)
            if predecessor is not None:
                require(paged and fleet.run.get('native_faa_seed', {}).get('v') == 2, D.REFUSED_POLICY)
                body['predecessor'] = predecessor[0]
            try:
                reply = fleet.client.request(OPERATION, body, deadline=deadline)
            except DynError as exc:
                if exc.status in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) and refresh_query():
                    continue
                raise
            fields = {'index', 'index_cid', 'page'} if paged else {'raw'}
            if predecessor is not None:
                fields.add('predecessor')
            require(type(reply) is dict and set(reply) == fields | {'source_head_cid','record','metadata'}
                    and reply['source_head_cid'] == active_query['source_head_cid']
                    and ids.cid(reply['record']) == active_query['record_cid'], D.REFUSED_PREDECESSOR)
            budget.check()
            return reply
    first = get(0)
    record = S.FAA_RECORD_V2.decode(first['record'])
    require(record['name'] == query['name'] and record['settlement'] == 'canonical'
            and S.binding_of(record) == S.binding_of(fleet.run), D.REFUSED_BINDING)
    signed = envelope.verify('faa-state', first['metadata'], fleet.client.control_key)
    require(S.FAA_STATE_METADATA.validate(signed.body) == {f.name: record[f.name] for f in S.FAA_STATE_METADATA.fields},
            D.REFUSED_BINDING)
    if predecessor is not None:
        previous_cid, previous = predecessor
        parent = S.validate_faa_parent(S.FAA_RECORD_V2.decode(first['predecessor']),
            binding=fleet.run, name=record['name'], version=record['version'], term=record['term'])
        require(type(previous) is FaaSnapshot and ids.cid(first['predecessor']) == previous_cid
                and parent['state_cid'] == ids.cid(previous.raw)
                and parent['state_digest'] == ids.sha256(previous.raw), D.REFUSED_DIGEST)
        require(ids.is_cid(previous_cid) and type(previous) is FaaSnapshot and
                (previous.run_id, previous.lineage_id, previous.name) ==
                (record['run_id'], record['lineage_id'], record['name']) and
                record.get('base') == previous.version and record['version'] == previous.version + 1
                and record['source_cid'] == previous_cid, D.REFUSED_PREDECESSOR,
                'native FAA install requires the immediately preceding local canonical record')
    if paged:
        descriptor = checked(first['index'], record, fleet.run, INDEX)
        require(first['index_cid'] == ids.cid(cbor.encode(descriptor)), D.REFUSED_DIGEST)
        pieces = []
        last_log = time.monotonic()
        for i, cid in enumerate(descriptor['page_cids']):
            reply = first if i == 0 else get(i)
            require(reply.get('predecessor') == first.get('predecessor') and
                    all(reply[k] == first[k] for k in ('record','metadata','index','index_cid'))
                    and ids.cid(reply['page']) == cid, D.REFUSED_DIGEST)
            page = checked(cbor.decode(reply['page']), record, fleet.run, PAGE)
            require(page['index'] == i and len(page['data']) == min(PAGE_BYTES, descriptor['byte_length']-i*PAGE_BYTES),
                    D.REFUSED_DIGEST)
            now = time.monotonic()
            if (
                (i + 1) % 10 == 0
                or (i + 1) == len(descriptor['page_cids'])
                or (now - last_log) >= PROGRESS_LOG_INTERVAL_S
            ):
                print(
                    f"NativeFaaInstall name={active_query['name']} page={i + 1}/{len(descriptor['page_cids'])}",
                    flush=True,
                )
                last_log = now
            pieces.append(page['data'])
        raw = b''.join(pieces)
    else:
        raw = first['raw']
    state = FaaSnapshot.from_record(query['name'], raw, record, run=fleet.run)
    budget.check()
    return record, state
