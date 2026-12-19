"""Current accepted G checkpoint source over the original installed rank MAC.

Restart reads take their own current cut and deadline. They neither renew the
expired numerical operation nor authorize another operation or state install.
"""
from copy import deepcopy
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from types import MappingProxyType

from mesh.control import schema as S
from mesh.control.native_checkpoint_policy import SOURCE_POLICY, validate
from mesh.control.native_checkpoint_source import PART_BYTES, PREFIX, source, read_manifest
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_checkpoint import CheckpointPublication, MAX_MANIFEST
from mesh.runtime.fleet_formats.tensors import unpacking_scope
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


OPERATIONS = ('NativeCheckpointSource', 'NativeCheckpointRead')
PREFETCH_PARTS = 32
_INDEXES = ContextVar('native_checkpoint_read_indexes', default=None)


@contextmanager
def read_scope():
    """Pure immutable size indexes for this request, never source decisions."""
    token = _INDEXES.set([])
    try:
        with unpacking_scope():yield
    finally:
        _INDEXES.reset(token)


class CheckpointPartSizes:
    """One immutable extent map, with no reader, clock or source authorization."""
    def __init__(self):
        self.lock = Lock()
        self.entry = None


def part_sizes(raw, run, read, boundary, *, shared=None):
    boundary()
    require(type(raw) is bytes and 0 < len(raw) <= MAX_MANIFEST, D.REFUSED_LIMIT)
    context = S.RUN_OBJECTS.encode(run)
    if shared is not None:
        require(type(shared) is CheckpointPartSizes, D.REFUSED_BINDING)
        with shared.lock:
            entry = shared.entry
        if entry is not None and entry[0] == raw and entry[1] == context:
            boundary()
            return entry[2]
    scope = _INDEXES.get()
    if scope is not None:
        for encoded, original, sizes in scope:
            if encoded == raw and original == context:
                boundary()
                return sizes
    publication = CheckpointPublication(raw, run, read, boundary=boundary)
    sizes = {}
    for row in publication.value['objects'].values():
        boundary()
        for i, cid in enumerate(row['parts']):
            size = min(512 << 10, row['size']-i*(512 << 10))
            require(cid not in sizes or sizes[cid] == size, D.REFUSED_BINDING)
            sizes[cid] = size
    sizes = MappingProxyType(sizes)
    # Bound both encoded input and the approximate Python index footprint.
    # Larger valid manifests still use the original checked uncached path.
    charge = len(raw)+len(context)+128*len(sizes)
    if charge <= 4 << 20:
        entry = raw, context, sizes
        if scope is not None and len(scope) < 2:
            scope.append(entry)
        if shared is not None:
            with shared.lock:
                shared.entry = entry
    boundary()
    return sizes


def _part_sizes(locator, cids, run, read, boundary):
    sizes = {cid: min(PART_BYTES, locator['size'] - i * PART_BYTES)
             for i, cid in enumerate(locator['parts'])}
    if any(cid not in sizes for cid in cids):
        manifest = read_manifest(locator, read, boundary)
        sizes.update(part_sizes(manifest, run, read, boundary))
    require(all(cid in sizes for cid in cids), D.REFUSED_PREDECESSOR)
    require(sum(sizes[cid] + 64 for cid in cids) + 256 <= S.BULK_BYTES, D.REFUSED_LIMIT)
    return sizes


def relay_parts(ctx, body):
    """Return only physical bytes named by this participant's committed G receipt."""
    if 'original' in body:
        from mesh.runtime.fleet_native_worker_checkpoint import relay
        return relay(ctx, body)
    require(set(body) == {'kind', 'head', 'source', 'sequence', 'cids'} and
            ids.is_cid(body['head']) and ids.is_cid(body['source']), D.REFUSED_BINDING)
    cids = body['cids']
    require(type(cids) is list and 0 < len(cids) <= 128 and all(ids.is_cid(cid) for cid in cids)
            and len(set(cids)) == len(cids), D.REFUSED_BINDING)
    runtime = ctx.context.relay_runtime
    budget = ReadBudget(ctx.deadline, ctx.cancel)
    budget.check()
    from mesh.control.services.native_execution import for_runtime
    service = ctx.context.publication_service
    require(service.owner_policy is not None and runtime.store is service.store and
            service.owner_policy.raw == S.RUN_OBJECTS.encode(runtime.ro), D.REFUSED_POLICY)
    reads = for_runtime(runtime, service.owner_policy).reads
    cut = reads._cut(binding=S.binding_of(runtime.ro),
        participant_id=ctx.participant_id, incarnation=ctx.incarnation, deadline=budget.deadline, cancel=budget.cancel)
    require(cut.head_cid == body['head'], D.HEAD_BELOW_FLOOR)
    require(validate(cut._run) == SOURCE_POLICY and cut._run == runtime.ro, D.REFUSED_POLICY)

    def read(cid):
        budget.check()
        raw = runtime._publication_blob(cid)
        require(raw is not None, D.RETRY_UNAVAILABLE)
        require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        return raw

    grants = {k: raw for (domain, partition, k), raw in cut._rows.items()
              if (domain, partition) == ('grants', '0')}
    value, _ = source(grants, cut._run, participant_id=ctx.participant_id,
                      incarnation=ctx.incarnation, sequence=body['sequence'])
    key = S.rest('native-canonical-checkpoint', ctx.participant_id, ctx.incarnation, body['sequence'])
    require(ids.cid(grants[key]) == body['source'], D.REFUSED_PREDECESSOR)
    from mesh.runtime.native_replay_jobs import _qualify
    member, _, qualification = _qualify(cut, cbor.decode(value['request'])['join_certificate'])
    require(member['node_pubkey'] == ctx.signer_key and member['package_digest'] == ctx.package_digest,
            D.REFUSED_AUTH)
    sizes = _part_sizes(value['manifest_locator'], cids, cut._run, read, budget.check)
    result = []
    for cid in cids:
        raw = read(cid)
        require(len(raw) == sizes[cid], D.REFUSED_DIGEST)
        result.append(raw)
    encoded = cbor.encode(result)
    require(len(encoded) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    require(qualification.data_throughput(ctx.participant_id, ctx.incarnation) > 0, D.REFUSED_CAPACITY)
    cut._participant_fences()
    cut._check_current()
    budget.check()
    return encoded


def part_reader(fleet, cut, sequence, source_cid):
    """Keep batched physical reads bound to one accepted floor and G record."""
    def check():
        cut._participant_fences()
        cut._check_current()

    def load(cids):
        local = {cid: cut.keeper.store.get(cid) for cid in cids}
        missing = [cid for cid in cids if local[cid] is None]
        if missing:
            fetch = getattr(fleet.reads.blob_get, 'checkpoint_parts', None)
            require(callable(fetch), D.RETRY_UNAVAILABLE)
            peer, values = fetch(head_cid=cut.head_cid, sequence=sequence, source=source_cid,
                                 cids=missing, deadline=cut.budget.deadline, cancel=cut.budget.cancel)
            cut.current_relays([peer], exact=True)
            local.update(zip(missing, values, strict=True))
        return local

    def many(cids):
        check()
        resident = set(cut.cache.resident_cids(cids, budget=cut.budget))
        local = load([cid for cid in cids if cid not in resident])
        def fetch_one(key):
            # A concurrently evicted cache hit still requires a physical read.
            return local[key] if key in local else load([key])[key]
        result = [cut.cache.get(cid, fetch_one, cut.budget, limit=PART_BYTES) for cid in cids]
        check()
        return result

    return many


def request(fleet, op, body, *, deadline, cancel):
    with read_scope():
        return _request(fleet, op, body, deadline=deadline, cancel=cancel)


def _request(fleet, op, body, *, deadline, cancel):
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    batch = type(body) is dict and 'v' in body
    require(op in OPERATIONS and type(body) is dict and set(body) == {'sequence'} |
        ({'source', 'v', 'cids'} if batch else {'source', 'cid'} if op == OPERATIONS[1] else set()), D.REFUSED_BINDING)
    require(not batch or op == OPERATIONS[1] and type(body['v']) is int and body['v'] == 2 and
        type(body['cids']) is list and 0 < len(body['cids']) <= 128 and
        all(ids.is_cid(cid) for cid in body['cids']) and len(set(body['cids'])) == len(body['cids']),
        D.REFUSED_BINDING)
    require(validate(fleet.learner.run_object) == SOURCE_POLICY, D.REFUSED_POLICY)
    budget = ReadBudget(deadline, cancel)
    cut = read_grant_cut(fleet, budget, qualify=True)
    pid, inc = fleet.learner.pid, fleet.learner.inc
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    value, observed = source(rows, cut._run, participant_id=pid, incarnation=inc, sequence=body['sequence'])
    from mesh.data.native_verification import NativeVerificationWork
    assignment = NativeVerificationWork(value['request'],value['assignment'],value['authorization']).validate(cut._run)
    member = cut.current_participant(pid).value
    require(assignment['capacity_class'] == member['capacity_class'], D.REFUSED_PACKAGE)
    raw = rows[S.rest('native-canonical-checkpoint', pid, inc, body['sequence'])]
    locator = value['manifest_locator']
    if op == OPERATIONS[0]:
        from mesh.control import txn as T
        names = [T.q_key(operation, pid, inc, body['sequence']) for operation in
            ('native-verification-issue', 'native-verification-complete', 'native-checkpoint')]
        result = dict(v=1, raw=raw, source=ids.cid(raw), source_head_cid=cut.head_cid,
            receipts={'op/'+name:rows['op/'+name] for name in names})
        require(len(cbor.encode(result)) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
    else:
        cids = body['cids'] if batch else [body['cid']]
        require(body['source'] == ids.cid(raw) and all(ids.is_cid(cid) for cid in cids), D.REFUSED_BINDING)
        many = part_reader(fleet, cut, body['sequence'], body['source'])
        sizes = _part_sizes(locator, cids, cut._run, lambda cid: many([cid])[0], budget.check)
        parts = []
        for cid, part in zip(cids, many(cids), strict=True):
            budget.check()
            require(type(part) is bytes and len(part) == sizes[cid] and ids.cid(part) == cid, D.REFUSED_DIGEST)
            parts.append(dict(cid=cid, raw=part))
        result = (dict(v=2, source=ids.cid(raw), parts=parts) if batch else
            dict(source=ids.cid(raw), **parts[0]))
        require(len(cbor.encode(result)) <= S.BULK_BYTES, D.REFUSED_LIMIT)
    cut._participant_fences(); cut._check_current(); fleet.learner._check(); budget.check()
    return result


class RankCheckpointSource:
    """Fully reconstruct the accepted numerical source, with no device import."""
    def __init__(self, client, run, sequence, *, deadline):
        self.client, self.run, self.sequence = client, deepcopy(run), sequence
        self.budget = ReadBudget(deadline, client.endpoint.cancel)
        self.original = self._source()
        self.cid = self.original['source']
        self.value, self.observed = source(self._rows(self.original['raw']), run,
            participant_id=client.context['participant_id'], incarnation=client.context['incarnation'],
            sequence=sequence)
        self._parts, self._bytes, self._plan, self._sizes, self._positions = OrderedDict(), 0, (), {}, {}

    def _rows(self, raw):
        # The supervisor already verified all original receipts in the same
        # current cut. The rank revalidates the row and its numerical closure;
        # receipts are delivered separately in the source response below.
        return {**self.original['receipts'], S.rest('native-canonical-checkpoint',
            self.client.context['participant_id'], self.client.context['incarnation'], self.sequence):raw}

    def _source(self):
        self.budget.check()
        value = self.client.request(OPERATIONS[0], dict(sequence=self.sequence), deadline=self.budget.deadline)
        from mesh.control import txn as T
        expected = {'op/'+T.q_key(operation, self.client.context['participant_id'],
            self.client.context['incarnation'], self.sequence) for operation in
            ('native-verification-issue', 'native-verification-complete', 'native-checkpoint')}
        require(type(value) is dict and set(value) == {'v', 'raw', 'source', 'source_head_cid', 'receipts'} and
            type(value['v']) is int and value['v'] == 1 and type(value['raw']) is bytes and
            len(value['raw']) <= S.CONTROL_BYTES and ids.cid(value['raw']) == value['source'] and
            ids.is_cid(value['source_head_cid']) and type(value['receipts']) is dict and
            set(value['receipts']) == expected and
            all(type(raw) is bytes and 0 < len(raw) <= 4096 for raw in value['receipts'].values()),
            D.REFUSED_BINDING)
        self.budget.check()
        return value

    def read(self, cid):
        self.budget.check()
        if cid in self._parts:
            raw = self._parts[cid]
            require(ids.cid(raw) == cid and len(raw) == self._sizes[cid], D.REFUSED_DIGEST)
            self._parts.move_to_end(cid)
            self.budget.check()
            return raw
        if cid in self._positions:
            cids, size = [], 256
            for candidate in self._plan[self._positions[cid]:]:
                if candidate in self._parts:continue
                charge = self._sizes[candidate]+64
                if cids and (len(cids) == PREFETCH_PARTS or size+charge > S.BULK_BYTES):break
                cids.append(candidate); size += charge
            self._batch(cids)
            self.budget.check()
            require(cid in self._parts, D.REFUSED_BINDING)
            return self._parts[cid]
        reply = self.client.request(OPERATIONS[1], dict(sequence=self.sequence, source=self.cid, cid=cid),
            deadline=self.budget.deadline)
        require(type(reply) is dict and set(reply) == {'source', 'cid', 'raw'} and
            reply['source'] == self.cid and reply['cid'] == cid and type(reply['raw']) is bytes and
            0 < len(reply['raw']) <= 512 << 10 and ids.cid(reply['raw']) == cid, D.REFUSED_DIGEST)
        self.budget.check()
        return reply['raw']

    def _batch(self, cids):
        self.budget.check()
        reply = self.client.request(OPERATIONS[1], dict(v=2, sequence=self.sequence,
            source=self.cid, cids=cids), deadline=self.budget.deadline)
        require(type(reply) is dict and set(reply) == {'v', 'source', 'parts'} and
            type(reply['v']) is int and reply['v'] == 2 and reply['source'] == self.cid and
            type(reply['parts']) is list and len(reply['parts']) == len(cids) and
            len(cbor.encode(reply)) <= S.BULK_BYTES, D.REFUSED_BINDING)
        for expected, part in zip(cids, reply['parts'], strict=True):
            require(type(part) is dict and set(part) == {'cid', 'raw'} and part['cid'] == expected and
                type(part['raw']) is bytes and len(part['raw']) == self._sizes[expected] and
                ids.cid(part['raw']) == expected, D.REFUSED_DIGEST)
            if expected in self._parts:
                self._bytes -= len(self._parts.pop(expected))
            while self._parts and (len(self._parts) >= 256 or self._bytes+len(part['raw']) > 8 << 20):
                _, previous = self._parts.popitem(last=False)
                self._bytes -= len(previous)
            self._parts[expected] = part['raw']; self._bytes += len(part['raw'])
        self.budget.check()
        return [self._parts[cid] for cid in cids]

    def samples(self):
        from mesh.runtime.fleet_native_faa_samples import sample_frame
        from mesh.runtime.fleet_native_checkpoint import sample_source
        raw = read_manifest(self.value['manifest_locator'], self.read, self.budget.check)
        publication = CheckpointPublication(raw, self.run, self.read, boundary=self.budget.check)
        self._sizes = part_sizes(raw, self.run, self.read, self.budget.check)
        job = envelope.open_envelope(cbor.decode(self.value['request'])['job'])['_body']
        expected = sample_source(job['batch']['batch_id'], self.observed['actual_tokens'], self.observed['samples_cid'])
        require(publication.value.get('samples') == expected, D.REFUSED_DIGEST)
        result = sample_frame(publication, self._batch) if expected['actual_tokens'] else None
        self.recheck()
        return result

    def publication(self):
        raw = read_manifest(self.value['manifest_locator'], self.read, self.budget.check)
        publication = CheckpointPublication(raw, self.run, self.read, boundary=self.budget.check)
        self._sizes = part_sizes(raw, self.run, self.read, self.budget.check)
        # Use the archive's ORIGINAL ordered records. Hash-order lookahead
        # fetches unrelated future arrays, evicts them before use and repeatedly
        # spends the same bounded read budget on identical immutable bytes.
        from mesh.runtime.fleet_native_checkpoint import CheckpointReadback
        from mesh.runtime.fleet_native_numerical import MLX
        view = CheckpointReadback(self.run, publication.read, boundary=self.budget.check)
        index = view.index(self.value['checkpoint'], boundary=self.budget.check)
        logical = [self.value['checkpoint']['root']]
        if index['format'] == MLX:
            logical.extend(cid for _, cid in index['payload'])
        else:
            from mesh.runtime.fleet_native_checkpoint import spark_chunks
            manifest = publication.read(index['payload'])
            state = view._spark_metadata(manifest, index)['state']
            logical.append(index['payload'])
            logical.extend(dict.fromkeys(spark_chunks(state)))
        samples = publication.value.get('samples')
        if samples and samples['actual_tokens']:
            from mesh.runtime.fleet_native_faa_samples import layouts, read as read_samples
            frame = read_samples(view, samples['cid'], batch_id=samples['batch_id'],
                                 actual_tokens=samples['actual_tokens'], boundary=self.budget.check)
            logical.append(samples['cid'])
            for group, specs in layouts().items():
                logical.extend(frame['leaves'][group][name] for name in specs)
        require(all(cid in publication.value['objects'] for cid in logical), D.REFUSED_BINDING)
        logical.extend(publication.value['objects'])
        self._plan = tuple(dict.fromkeys(part for cid in logical
            for part in publication.value['objects'][cid]['parts']))
        self._positions = {cid:i for i,cid in enumerate(self._plan)}
        require(publication.validate(self.observed['after']) == self.value['checkpoint'], D.REFUSED_DIGEST)
        self.recheck()
        return publication

    def recheck(self):
        current = self._source()
        require(current['source'] == self.cid and current['raw'] == self.original['raw'] and
            current['receipts'] == self.original['receipts'], D.HEAD_BELOW_FLOOR)


def committed_member(accepted, fetch, cid, *, boundary):
    """Follow only the exact G row/receipts in this adopted head snapshot."""
    run = accepted.run_object
    require(validate(run) == SOURCE_POLICY, D.REFUSED_POLICY)
    bundle = S.HEAD_BUNDLE.decode(fetch(accepted.head['head_bundle_cid']))
    rows = cbor.decode(fetch(bundle['snapshot_cid']))
    S.snapshot_bytes(rows)
    grants = {row['k']:row['row'] for row in rows if (row['domain'],row['partition']) == ('grants','0')}
    for key, raw in grants.items():
        boundary()
        if not key.startswith(PREFIX):continue
        coordinates = key[len(PREFIX):].split('/')
        require(len(coordinates) == 3 and all(v.isdecimal() and str(int(v)) == v
            for v in coordinates[1:]), D.REFUSED_BINDING)
        pid, inc, sequence = coordinates[0], int(coordinates[1]), int(coordinates[2])
        value, _ = source(grants, run, participant_id=pid, incarnation=inc, sequence=sequence)
        locator = value['manifest_locator']
        if cid in locator['parts']:
            raw = fetch(cid)
            from mesh.control.native_checkpoint_source import PART_BYTES
            require(type(raw) is bytes and len(raw) == min(PART_BYTES,
                locator['size']-locator['parts'].index(cid)*PART_BYTES) and ids.cid(raw) == cid, D.REFUSED_DIGEST)
            return raw
        manifest = read_manifest(locator, fetch, boundary)
        sizes = part_sizes(manifest, run, fetch, boundary)
        if cid in sizes:
            raw = fetch(cid)
            require(type(raw) is bytes and len(raw) == sizes[cid] and ids.cid(raw) == cid, D.REFUSED_DIGEST)
            return raw
    return None
