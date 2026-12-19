"""Durable original checkpoint operands for an independent native replay.

The signed quota is shared by every retained before/after snapshot. Chunks
are content addressed and deduplicated; incomplete captures keep their bytes
and consume quota. This local store is neither a replica nor an attestation.
Original Spark/MLX readers still validate each byte when reconstructing state.
"""
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from mesh.control.native_replay_policy import validate as policy
from mesh.runtime.fleet_formats.tensors import TypedDecodeCache, pack, unpack, unpacking_scope
from mesh.runtime.fleet_native_numerical import validate, SPARK, MLX, mlx_record_preimage
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


MAX_OBJECT = (16 << 20) + 4096
ROW_CHARGE = 8192
MAX_RECORDS = 1 << 20
_index_metadata = TypedDecodeCache()


@unpacking_scope(shared=_index_metadata)
def _index_fields(raw):
    """Parse only immutable fields; the caller checks its own quota and reference."""
    value = unpack(raw)
    require(type(value) is dict and set(value) == {'v', 'format', 'observation', 'payload', 'bytes'} and
        type(value['v']) is int and value['v'] == 1 and value['format'] in (SPARK, MLX) and
        type(value['bytes']) is int and value['bytes'] > 0,
        D.REFUSED_BINDING)
    require(validate(value['observation'])['format'] == value['format'], D.REFUSED_BINDING)
    if value['format'] == SPARK:
        require(ids.is_cid(value['payload']), D.REFUSED_BINDING)
    else:
        entries = value['payload']
        require(type(entries) is tuple and 1 < len(entries) <= MAX_RECORDS and
            all(type(p) is tuple and len(p) == 2 and type(p[0]) is str and
                0 < len(p[0]) <= 4096 and ids.is_cid(p[1]) for p in entries) and
            entries[0][0] == 'header' and len({p[0] for p in entries}) == len(entries), D.REFUSED_BINDING)
    return value['format'], value['bytes'], tuple(value['observation'].items()), value['payload']


# A resident and its verifier revisit the same before/after indexes. Retain
# only small index preimages. No device payload or disk/read verdict is held.
_small_index_fields = lru_cache(maxsize=8)(_index_fields)


class NativeReplayArchive:
    def __init__(self, journal, *, run, identity):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        require(type(journal) is OwnerRpcJournal and journal.same_boot, D.UNKNOWN_COMMIT)
        self.journal, self.policy = journal, policy(run)
        require(type(identity) is bytes, D.REFUSED_BINDING)
        # Only derived schedule metadata for the two ends of a replay. Both
        # the original index and its physical payload are read and hashed on
        # every use, including hits. No live source decision is cached.
        self._schedules = OrderedDict()
        bound = pack(dict(identity=identity, policy=self.policy))
        with journal.lock:
            db = journal.db
            db.execute('CREATE TABLE IF NOT EXISTS native_replay_identity '
                '(id INTEGER PRIMARY KEY CHECK(id=1), raw BLOB NOT NULL)')
            old = db.execute('SELECT raw FROM native_replay_identity WHERE id=1').fetchone()
            require(old is None or old[0] == bound, D.PAYLOAD_FORK)
            db.execute('INSERT OR IGNORE INTO native_replay_identity VALUES (1,?)', (bound,))
            db.execute('CREATE TABLE IF NOT EXISTS native_replay_object '
                '(cid BLOB PRIMARY KEY, raw BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS native_replay_size '
                '(id INTEGER PRIMARY KEY CHECK(id=1), bytes INTEGER NOT NULL)')
            size = db.execute('SELECT COALESCE(SUM(length(raw)+?),0) FROM native_replay_object',
                (ROW_CHARGE,)).fetchone()[0]
            old = db.execute('SELECT bytes FROM native_replay_size WHERE id=1').fetchone()
            require(old is None or old[0] == size, D.UNKNOWN_COMMIT)
            require(size <= self.policy['checkpoint_quota_bytes'], D.REFUSED_LIMIT)
            db.execute('INSERT OR IGNORE INTO native_replay_size VALUES (1,?)', (size,))

    @contextmanager
    def _locked(self, boundary):
        lock = self.journal.lock
        contended = not lock.acquire(blocking=False)
        if contended:
            while not lock.acquire(timeout=0.01):
                boundary()
        try:
            if contended:
                boundary()
            yield
        finally:
            lock.release()

    def put(self, raw, *, boundary):
        boundary()
        require(self.journal.same_boot, D.UNKNOWN_COMMIT)
        require(type(raw) is bytes and 0 < len(raw) <= MAX_OBJECT, D.REFUSED_LIMIT)
        cid = ids.cid(raw)
        with self._locked(boundary):
            db = self.journal.db
            db.execute('BEGIN IMMEDIATE')
            try:
                old = db.execute('SELECT raw FROM native_replay_object WHERE cid=?', (cid,)).fetchone()
                if old is not None:
                    require(old[0] == raw, D.REFUSED_DIGEST)
                else:
                    size = db.execute('SELECT bytes FROM native_replay_size WHERE id=1').fetchone()[0]
                    charge = len(raw) + ROW_CHARGE
                    require(size + charge <= self.policy['checkpoint_quota_bytes'], D.REFUSED_LIMIT,
                        'retained original numerical replay checkpoints exhausted their signed quota')
                    db.execute('INSERT INTO native_replay_object VALUES (?,?)', (cid, raw))
                    db.execute('UPDATE native_replay_size SET bytes=? WHERE id=1', (size + charge,))
                boundary()
                db.execute('COMMIT')
            except BaseException:
                db.execute('ROLLBACK')
                raise
        return cid

    def read(self, cid, *, boundary):
        boundary()
        require(self.journal.same_boot and ids.is_cid(cid), D.UNKNOWN_COMMIT)
        with self._locked(boundary):
            row = self.journal.db.execute('SELECT substr(raw,1,?) FROM native_replay_object WHERE cid=?',
                (MAX_OBJECT + 1, cid)).fetchone()
        require(row is not None and 0 < len(row[0]) <= MAX_OBJECT and ids.cid(row[0]) == cid,
            D.REFUSED_DIGEST, 'original numerical checkpoint object missing or changed')
        boundary()
        return row[0]

    def writer(self, *, boundary):
        return _Capture(self, boundary)

    def index(self, reference, *, boundary=lambda: None):
        require(type(reference) is dict and set(reference) == {'v', 'format', 'root'} and
            type(reference['v']) is int and reference['v'] == 1 and reference['format'] in (SPARK, MLX) and
            ids.is_cid(reference['root']), D.REFUSED_BINDING)
        raw = self.read(reference['root'], boundary=boundary)
        parse = _small_index_fields if len(raw) <= 256 << 10 else _index_fields
        format_name, size, observation, payload = parse(raw)
        require(format_name == reference['format'] and size <= self.policy['max_checkpoint_bytes'],
                D.REFUSED_BINDING)
        boundary()
        return dict(v=1, format=format_name, bytes=size, observation=dict(observation), payload=payload)

    @staticmethod
    def _spark_metadata(manifest, index):
        row = unpack(manifest)
        require(type(row) is dict and set(row) == {'format', 'context', 'state', 'rng', 'steps', 'tokens',
            'elapsed_ns'} and row['format'] == 'spark-local-chunks-v1', D.REFUSED_BINDING)
        # unpack has checked the inverse encoding of every child. Reuse those
        # exact bytes when hashing the numerical fields of the manifest.
        _, fields = cbor.decode(manifest)
        elapsed = pack('elapsed_ns')
        numeric = cbor.encode(['map', [entry for entry in fields if entry[0] != elapsed]])
        require(ids.sha256(numeric) == index['observation']['digest'] and
            (row['steps'], row['tokens']) == (index['observation']['steps'],
                index['observation']['productive_tokens']), D.REFUSED_DIGEST)
        return row

    def _mlx_header_bytes(self, index, *, boundary):
        """Prove membership of the header in the original full MLX stream root."""
        import hashlib
        records = index['payload']
        # MLX's original root commits to each record name, byte length and SHA256.
        # Read the physical lengths in bounded groups without copying model tensors.
        digest, total = hashlib.sha256(), 0
        with self._locked(boundary):
            for start in range(0, len(records), 128):
                boundary()
                group = records[start:start+128]
                cids = [cid for _, cid in group]
                placeholders = ','.join('?' for _ in cids)
                sizes = dict(self.journal.db.execute(
                    f'SELECT cid,length(raw) FROM native_replay_object WHERE cid IN ({placeholders})', cids))
                require(sizes.keys() == set(cids), D.REFUSED_DIGEST)
                for name, cid in group:
                    size = sizes[cid]
                    require(0 < size <= MAX_OBJECT, D.REFUSED_LIMIT)
                    total += size
                    digest.update(mlx_record_preimage(name, size, cid[len(ids.CID_PREFIX):]))
        require(total == index['bytes'] and digest.digest() == index['observation']['digest'], D.REFUSED_DIGEST)
        return self.read(records[0][1], boundary=boundary)

    def _mlx_header(self, index, *, boundary):
        return unpack(self._mlx_header_bytes(index, boundary=boundary))

    def window_tokens(self, reference, observation, *, accumulation, boundary):
        """Read the original partially accumulated window, including a warm initial checkpoint."""
        index = self.index(reference, boundary=boundary)
        require(index['observation'] == observation, D.REFUSED_DIGEST)
        if index['format'] == SPARK:
            manifest = self.read(index['payload'], boundary=boundary)
            row = self._spark_metadata(manifest, index)
            window = row['state'].get('gradient_window')
        else:
            header = self._mlx_header(index, boundary=boundary)
            require(type(header) is dict, D.REFUSED_DIGEST)
            window = header.get('accumulation')
        require(type(window) is dict and type(window.get('count')) is int and window['count'] == accumulation
                and type(window.get('microsteps')) is int and window['microsteps'] == observation['microsteps']
                and 0 < window['microsteps'] < accumulation and type(window.get('tokens')) is int
                and window['microsteps'] <= window['tokens'] <= observation['productive_tokens'], D.REFUSED_DIGEST)
        boundary()
        return window['tokens']

    def checkpoint_schedule(self, reference, *, boundary):
        """Read the scheduler carried by these exact numerical checkpoint bytes."""
        index = self.index(reference, boundary=boundary)
        if index['format'] == MLX:
            manifest = self._mlx_header_bytes(index, boundary=boundary)
            cid = index['payload'][0][1]
        else:
            cid = index['payload']
            manifest = self.read(cid, boundary=boundary)
        # The index pins the numerical digest and counters separately from
        # the manifest CID. An alternative index must pass all three checks.
        observed = index['observation']
        key = (index['format'], cid, observed['digest'], observed['steps'], observed['productive_tokens'])
        with self._locked(boundary):
            raw = self._schedules.get(key)
        if raw is None:
            if index['format'] == MLX:
                raw = pack(unpack(manifest).get('schedule'))
            else:
                raw = pack(self._spark_metadata(manifest, index)['state'].get('native_schedule'))
            if len(raw) <= 65536:
                with self._locked(boundary):
                    self._schedules[key] = raw
                    while len(self._schedules) > 2:
                        self._schedules.popitem(last=False)
        boundary()
        return unpack(raw)

    def spark_bundle(self, reference, *, boundary):
        from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle
        index = self.index(reference, boundary=boundary)
        require(index['format'] == SPARK, D.REFUSED_BINDING)
        manifest = self.read(index['payload'], boundary=boundary)
        self._spark_metadata(manifest, index)
        def chunk(digest):
            require(type(digest) is str and len(digest) == 64 and
                all(c in '0123456789abcdef' for c in digest), D.REFUSED_BINDING)
            return self.read(ids.CID_PREFIX + bytes.fromhex(digest), boundary=boundary)
        # No directory is read: the original CheckpointBundle.get hashes every
        # returned chunk again, followed by the actual backend restore preflight.
        return CheckpointBundle(Path('.'), manifest, read_chunk=chunk)

    def mlx_records(self, reference, *, boundary):
        import hashlib
        from mesh.participant.backends.mlx_native.checkpoint import Record
        index = self.index(reference, boundary=boundary)
        require(index['format'] == MLX, D.REFUSED_BINDING)
        digest, size = hashlib.sha256(), 0
        for name, cid in index['payload']:
            raw = self.read(cid, boundary=boundary)
            digest.update(mlx_record_preimage(name, len(raw), ids.sha256(raw)))
            size += len(raw)
            require(size <= index['bytes'], D.REFUSED_LIMIT)
            yield Record(name, raw)
        require(size == index['bytes'] and digest.digest() == index['observation']['digest'], D.REFUSED_DIGEST)
        boundary()


class _Capture:
    def __init__(self, archive, boundary):
        require(callable(boundary), D.REFUSED_BINDING)
        self.archive, self.boundary = archive, boundary
        self.size, self.records, self.manifest = 0, [], None

    def _put(self, raw):
        require(self.size + len(raw) <= self.archive.policy['max_checkpoint_bytes'], D.REFUSED_LIMIT)
        cid = self.archive.put(raw, boundary=self.boundary)
        self.size += len(raw)
        return cid

    def spark_chunk(self, digest, raw):
        require(type(digest) is str and ids.sha256(raw).hex() == digest, D.REFUSED_DIGEST)
        self._put(raw)

    def spark_manifest(self, raw):
        require(self.manifest is None and not self.records, D.REFUSED_STATE)
        self.manifest = self._put(raw)

    def mlx_record(self, record):
        require(self.manifest is None and len(self.records) < MAX_RECORDS, D.REFUSED_LIMIT)
        self.records.append((record.name, self._put(record.payload)))

    def finish(self, observation):
        validate(observation)
        require((self.manifest is not None and not self.records if observation['format'] == SPARK else
            self.manifest is None and len(self.records) > 1), D.REFUSED_STATE)
        index = pack(dict(v=1, format=observation['format'], observation=observation,
            payload=self.manifest if self.manifest is not None else tuple(self.records), bytes=self.size))
        root = self.archive.put(index, boundary=self.boundary)
        return dict(v=1, format=observation['format'], root=root)
