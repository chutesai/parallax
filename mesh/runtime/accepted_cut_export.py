"""Bounded local artifacts containing complete, originally signed head closures.

This is an evidence container, not a wire record or an authority source. It
retains every signed byte and every declared dependency, including full state
pages and receipts. Readers must independently authenticate the closure using
their own root, run binding, observation time and serving-relay evidence.
"""
from contextlib import contextmanager
from contextvars import ContextVar

from mesh.control import heads as H, schema as S
from mesh.runtime.committed_reads import CidCache, CommittedReadCut, ReadBudget, require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MAX_OBJECTS = 4096
MAX_BYTES = 64 << 20  # Local artifact total; individual original caps stay 1 MiB.


def _collect(cut, *, stopped=None):
    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    require(cut._run['v'] == 2 and cut._run['execution_profile'] in ('cpu','sim'), D.REFUSED_POLICY)
    return _contents(cut, stopped=stopped)


def _contents(cut, *, stopped=None):
    """Complete bounded bytes, after the caller's profile admission."""
    accepted = cut._check_current()
    blobs = {}
    size = len(accepted.head_env)

    def add(cid):
        nonlocal size
        if stopped is not None:
            require(not stopped.is_set(), D.RETRY_UNAVAILABLE)
        if cid in blobs:return
        require(len(blobs) < MAX_OBJECTS, D.REFUSED_LIMIT)
        raw = cut.blob(cid)  # Original live floor, deadline and CID checks.
        require(len(raw) <= H.V2_SNAPSHOT_BYTES, D.REFUSED_LIMIT)
        size += len(raw)
        require(size < MAX_BYTES, D.REFUSED_LIMIT)
        blobs[cid] = raw

    # The physical install just read many of these pages. Read those still
    # resident before misses displace them. Every byte goes through cut.blob
    # and the export limits, even if a concurrent reader evicts a hinted CID.
    dependencies = [entry['cid'] for entry in cut._dependencies]
    if isinstance(cut.cache, CidCache):
        for cid in cut.cache.resident_cids(dependencies, budget=cut.budget):
            add(cid)
    for field in (*S.SNAPSHOT_FIELDS,'head_bundle_cid'):add(cut._head[field])
    bundle = S.HEAD_BUNDLE.decode(blobs[cut._head['head_bundle_cid']])
    for field in ('snapshot_cid','source_vector_cid','dependency_vector_cid'):add(bundle[field])
    for cid in dependencies:add(cid)
    # The signed head commits the order catalog indirectly through its policy.
    # T03/T06 needs the exact catalog bytes even when the dependency vector
    # contains only the policy copy and the individual order rows.
    add(S.POLICY_COPIES.decode(blobs[cut._head['policy_cid']])['orders_cid'])
    cut._participant_fences();cut._check_current()
    return dict(v=1,head=accepted.head_env,blobs=[[cid,value] for cid,value in sorted(blobs.items())])


def collect(cut):
    raw = cbor.encode(_collect(cut))
    require(len(raw) <= MAX_BYTES, D.REFUSED_LIMIT)
    cut._participant_fences();cut._check_current()
    return raw


_opened_export = ContextVar('opened_causal_export', default=None)


@contextmanager
def unpacking_scope():
    """Share only container parsing for one native observation of immutable bytes."""
    token = _opened_export.set(())
    try:
        yield
    finally:
        _opened_export.reset(token)


def unpack(raw):
    head,blobs,_ = unpack_with_reads(raw)
    return head,blobs


def unpack_with_reads(raw):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, D.REFUSED_LIMIT)
    prior = _opened_export.get()
    if prior and prior[0] is raw:
        _, head, items, reads = prior
        return head, dict(items), reads
    try:value = cbor.decode(raw,max_size=MAX_BYTES)
    except cbor.CanonicalError as exc:
        from mesh.wire.status import DynError
        raise DynError(D.RECORD_REJECTED,'noncanonical causal export') from exc
    require(type(value) is dict and type(value.get('v')) is int and
        ((value['v'] == 1 and set(value) == {'v','head','blobs'}) or
         (value['v'] == 2 and set(value) == {'v','head','blobs','relay_reads'}))
        and type(value['head']) is bytes and 0 < len(value['head']) <= S.CONTROL_HEAD.max_size+1024
        and type(value['blobs']) is list and 0 < len(value['blobs']) <= MAX_OBJECTS, D.RECORD_REJECTED)
    items = value['blobs']
    require(all(type(row) is list and len(row) == 2 and ids.is_cid(row[0])
        and type(row[1]) is bytes and 0 < len(row[1]) <= H.V2_SNAPSHOT_BYTES for row in items), D.RECORD_REJECTED)
    require([row[0] for row in items] == sorted({row[0] for row in items}), D.REFUSED_DUPLICATE)
    require(all(ids.cid(data) == cid for cid,data in items), D.REFUSED_DIGEST)
    reads=value.get('relay_reads',[])
    require(type(reads) is list and (value['v'] == 1 or 0 < len(reads) <= 7)
        and all(type(data) is bytes and 0 < len(data) <= 2*H.V2_SNAPSHOT_BYTES for data in reads),D.RECORD_REJECTED)
    reads = tuple(reads)
    if prior is not None:
        # The cut verifier adds inline rows to its own map. Neither those
        # additions nor any caller mutation can change the physical export.
        _opened_export.set((raw, value['head'], tuple((cid, data) for cid, data in items), reads))
    return value['head'],dict(items),reads


def collect_attested(cut,reads,*,extra_blobs=()):
    require(type(reads) is tuple and 0 < len(reads) <= 7,D.REFUSED_RECEIPT,'original native read evidence required')
    original=_collect(cut)
    return _attested(cut, reads, original, extra_blobs)


def prepare_with_replica_reads(cut, prepare, *, worker_name):
    """Join pure source preparation and the exact signed replica reads on one pinned cut."""
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy
    from dataclasses import replace
    from threading import Event

    require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
    stopped = Event()
    original_budget = cut.budget

    class ReadCancel:
        def is_set(self):
            parent = original_budget.cancel
            return stopped.is_set() or (parent is not None and parent.is_set())

    # Both branches consume the same pinned cut and concrete signed-time
    # budget. A failure cancels only these reads, never the enclosing caller.
    reader = copy(cut)
    reader.budget = replace(original_budget, cancel=ReadCancel())

    def run_preparation():
        try:
            with cbor.decoding_scope():
                return prepare(reader)
        except BaseException:
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix=worker_name) as worker:
        pending = worker.submit(run_preparation)
        try:
            reads = reader.exact_relay_transcripts()
            require(type(reads) is tuple and 0 < len(reads) <= 7, D.REFUSED_RECEIPT)
        except BaseException:
            if stopped.is_set():
                # Preserve the preparation failure that cancelled the native Get.
                pending.result()
            stopped.set()
            raise
        prepared = pending.result()
    # The worker only reads. A refusal on either path cannot sign or persist
    # anything. Recheck the original floor/fence before combining the results.
    cut._participant_fences()
    cut._check_current()
    return prepared, reads


def collect_live_attested(cut):
    """Read immutable closure bytes while the original replicas answer the same cut."""
    def collect_closure(reader):
        return _collect(reader, stopped=reader.budget.cancel)

    original, reads = prepare_with_replica_reads(cut, collect_closure, worker_name='closure-export')
    return _attested(cut, reads, original, ())


def _attested(cut, reads, original, extra_blobs):
    # Additional unpublished bytes remain only content-addressed input. Their
    # original owning signature must be checked by the independent consumer.
    # Assemble the document before its ONE canonical encode/full validation;
    # decoding/re-encoding the entire model adds no source authorization.
    require(type(extra_blobs) is tuple and len(extra_blobs)<=MAX_OBJECTS,D.REFUSED_LIMIT)
    blobs=dict(original['blobs'])
    for cid,value in extra_blobs:
        require(ids.is_cid(cid) and type(value) is bytes and 0<len(value)<=H.V2_SNAPSHOT_BYTES
            and ids.cid(value)==cid,D.REFUSED_DIGEST)
        require(cid not in blobs or blobs[cid]==value,D.PAYLOAD_FORK)
        blobs[cid]=value
    require(len(blobs)<=MAX_OBJECTS,D.REFUSED_LIMIT)
    original['blobs']=[[cid,value] for cid,value in sorted(blobs.items())]
    raw=cbor.encode(dict(original,v=2,relay_reads=list(reads)))
    unpack_with_reads(raw)
    cut._participant_fences();cut._check_current()
    return raw


def supervisor_export(fleet,body,*,deadline,cancel,attested=False,expected_head=None):
    """Durably retain a full original cut outside the bounded rank response.

    Rank IPC receives only its CID and byte length. The qualification observer
    reads the immutable artifact from the supervisor journal and still owns
    independent root, run, source and physical-state verification.
    """
    import time
    budget = ReadBudget(deadline,cancel)
    budget.check()
    require(type(body) is dict and not body, D.REFUSED_BINDING)
    require(fleet.journal.same_boot, D.UNKNOWN_COMMIT)
    fleet.learner._check()
    cut = fleet.reads.cut(deadline=deadline,cancel=cancel)
    if expected_head is not None:
        require(cut.head_cid == expected_head, D.HEAD_BELOW_FLOOR)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(fleet.learner.run_object), D.WRONG_RUN)
    if attested:
        # Request every actual serving replica under this SAME original cut
        # and budget. The saved transcripts supply provenance, never permission
        # for another effect or a cached replacement for these native reads.
        raw=collect_live_attested(cut)
    else:raw = collect(cut)
    # Hash the complete immutable export before reserving either journal lock.
    # The writer still checks its current source and fences after acquisition.
    budget.check()
    cid = ids.cid(raw)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        require(not fleet._closed, D.REFUSED_STATE)
        fleet.learner._check()
        cut._participant_fences();cut._check_current()
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        db = fleet.journal.db
        if attested:
            table, key, identity = 'trainer_causal_native', 'export_cid', cid
            schema = '(export_cid BLOB PRIMARY KEY, head_cid BLOB NOT NULL, raw BLOB NOT NULL)'
            insert = 'INSERT INTO trainer_causal_native VALUES (?,?,?)'
            parameters = (cid, cut.head_cid, raw)
        else:
            table, key, identity = 'trainer_causal_cut', 'head_cid', cut.head_cid
            schema = '(head_cid BLOB PRIMARY KEY, raw BLOB NOT NULL)'
            insert = 'INSERT INTO trainer_causal_cut VALUES (?,?)'
            parameters = (cut.head_cid, raw)
        lookup = f'SELECT raw FROM {table} WHERE {key}=?'
        with _bounded_statements(db, min(deadline, cut.budget.deadline), cut.budget.cancel) as execute:
            exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            prior = execute(lookup, (identity,)).fetchone() if exists else None
            if prior is None:
                # Acquire the original writer before checking capacity or creating
                # the table. Another connection may have filled this slot meanwhile.
                execute('BEGIN IMMEDIATE')
                try:
                    cut._participant_fences()
                    cut._check_current()
                    execute(f'CREATE TABLE IF NOT EXISTS {table} {schema}')
                    prior = execute(lookup, (identity,)).fetchone()
                    if prior is None:
                        count, = execute(f'SELECT COUNT(*) FROM {table}').fetchone()
                        require(count < cut._run['retained_head_window'], D.REFUSED_LIMIT, 'causal retention full')
                        execute(insert, parameters)
                    cut._participant_fences()
                    cut._check_current()
                    execute('COMMIT')
                except BaseException:
                    if db.in_transaction:
                        db.execute('ROLLBACK')
                    raise
            if prior is not None:
                require(prior[0] == raw, D.PAYLOAD_FORK)
        result = dict(head_cid=cut.head_cid,export_cid=cid,byte_length=len(raw))
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        cut._participant_fences();cut._check_current()
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        return result


def checkpoint(fleet):
    """Fresh read-only evidence query within the original signed CPU lifetime.

    No pending mutation enters this retry loop or receives another deadline.
    Only the independently authenticated observer can qualify the saved bytes.
    """
    from mesh.runtime.fleet_cpu_faa_packet import training_read
    return _checked_checkpoint(training_read(fleet,fleet.run,'CpuCausalNativeExport',{}))


def checkpoint_after(fleet, after):
    """Authenticate the original opening of a successor-bound native export."""
    import time
    from mesh.runtime.fleet_cpu_faa_packet import checked_preflight_head, training_read

    reply = training_read(fleet, fleet.run, 'CpuCausalNativeExport', {'after': after})
    require(type(reply) is dict and set(reply) in (
        {'head', 'observed_unix_ms'}, {'head', 'observed_unix_ms', 'source'}), D.REFUSED_BINDING)
    head = checked_preflight_head(fleet, fleet.run, reply['head'])
    cid = ids.cid(reply['head'])
    observed = reply['observed_unix_ms']
    require(type(observed) is int and observed > 0, D.REFUSED_BINDING)
    age = observed - head['time_unix_ms']
    eligible = cid != after and 0 <= age <= fleet.run['limits']['rpc_submit_deadline_ms'] // 2
    require(('source' in reply) == eligible, D.REFUSED_BINDING)
    if not eligible:
        if cid == after:
            time.sleep(.05)
        return cid, None
    source = _checked_checkpoint(reply['source'])
    require(source['head_cid'] == cid, D.REFUSED_DIGEST)
    return cid, source


def _checked_checkpoint(result):
    require(type(result) is dict and set(result) == {'head_cid','export_cid','byte_length'}
        and ids.is_cid(result['head_cid']) and ids.is_cid(result['export_cid'])
        and type(result['byte_length']) is int and 0 < result['byte_length'] <= MAX_BYTES,D.REFUSED_DIGEST)
    return result
