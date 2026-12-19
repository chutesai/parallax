"""Retain the measured N wire bytes for a confirmed optimizer update under its original job."""
import hashlib

from mesh.control.native_faa_paging import validate
from mesh.control.native_faa_seed import NAMES
from mesh.runtime.join_control_pack import require
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def retain(relay, packets, origins):
    producer = relay.producer
    journal = producer.operation.numerical
    budget = producer.budget
    page_bytes = validate(relay.fleet.run)['page_bytes']
    require(packets.keys() == set(NAMES), D.REFUSED_BINDING)
    records = {}
    for name, raw in packets.items():
        require(type(raw) is bytes and 0 < len(raw) <= journal.archive.policy['checkpoint_quota_bytes'],
                D.REFUSED_LIMIT)
        pages = []
        for offset in range(0, len(raw), page_bytes):
            pages.append(journal.archive.put(raw[offset:offset+page_bytes], boundary=budget.check))
        records[name] = dict(cid=ids.cid(raw), size=len(raw), pages=pages)
    job = ids.cid(relay.original['job'])
    entry = cbor.encode(dict(v=1, job=job, records=records))
    root = journal.archive.put(entry, boundary=budget.check)
    require(origins and origins[-1]['job'] == job, D.REFUSED_RECEIPT)
    sources = journal.archive.put(cbor.encode(dict(v=1, job=job, origins=origins)), boundary=budget.check)
    _publish(journal, job, root, sources, budget)


def _publish(journal, job, packets, sources, budget):
    # The two roots refer to already staged immutable objects. Expose both
    # together, including on restart after a failed or cancelled second write.
    db = journal.journal.db
    with budget.locked(journal.journal.lock), _bounded_statements(
            db, budget.deadline, budget.cancel, check_source=journal._check) as execute:
        execute('BEGIN IMMEDIATE')
        try:
            for table, root in (('native_faa_update_packets', packets), ('native_faa_update_sources', sources)):
                execute(f'CREATE TABLE IF NOT EXISTS {table} (job BLOB PRIMARY KEY, root BLOB NOT NULL)')
                execute(f'INSERT OR IGNORE INTO {table} VALUES (?, ?)', (job, root))
                require(execute(f'SELECT root FROM {table} WHERE job=?', (job,)).fetchone() == (root,),
                        D.PAYLOAD_FORK)
            execute('COMMIT')
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
    budget.check()


def read(journal, job, run, budget, *, payloads=False, inventory=False):
    page_bytes = validate(run)['page_bytes']
    require(ids.is_cid(job), D.REFUSED_BINDING)
    with budget.locked(journal.journal.lock), _bounded_statements(
            journal.journal.db, budget.deadline, budget.cancel, check_source=journal._check) as execute:
        require(execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_faa_update_packets'")
                .fetchone() is not None, D.UNKNOWN_COMMIT)
        row = execute('SELECT root FROM native_faa_update_packets WHERE job=?', (job,)).fetchone()
    require(row is not None and ids.is_cid(row[0]), D.UNKNOWN_COMMIT)
    entry = cbor.decode(journal.archive.read(row[0], boundary=budget.check))
    require(type(entry) is dict and set(entry) == {'v', 'job', 'records'} and type(entry['v']) is int
            and entry['v'] == 1 and entry['job'] == job and type(entry['records']) is dict
            and entry['records'].keys() == set(NAMES), D.REFUSED_DIGEST)
    result = {}
    for name, record in entry['records'].items():
        require(type(record) is dict and set(record) == {'cid', 'size', 'pages'} and ids.is_cid(record['cid'])
                and type(record['size']) is int and 0 < record['size'] <= journal.archive.policy['checkpoint_quota_bytes']
                and type(record['pages']) is list and len(record['pages']) == (record['size']-1)//page_bytes + 1,
                D.REFUSED_DIGEST)
        digest = hashlib.sha256()
        parts = []
        for i, cid in enumerate(record['pages']):
            require(ids.is_cid(cid), D.REFUSED_DIGEST)
            part = journal.archive.read(cid, boundary=budget.check)
            require(len(part) == min(page_bytes, record['size'] - i*page_bytes), D.REFUSED_DIGEST)
            digest.update(part)
            if payloads:
                parts.append(part)
        require(ids.CID_PREFIX + digest.digest() == record['cid'], D.REFUSED_DIGEST)
        if payloads:
            result[name] = b''.join(parts)
    budget.check()
    return entry['records'] if inventory else result if payloads else None


def read_origins(journal, job, budget):
    from mesh.runtime.fleet_native_faa_origin import validate as validate_origin
    require(ids.is_cid(job), D.REFUSED_BINDING)
    with budget.locked(journal.journal.lock), _bounded_statements(
            journal.journal.db, budget.deadline, budget.cancel, check_source=journal._check) as execute:
        row = execute('SELECT root FROM native_faa_update_sources WHERE job=?', (job,)).fetchone()
    require(row is not None and ids.is_cid(row[0]), D.UNKNOWN_COMMIT)
    entry = cbor.decode(journal.archive.read(row[0], boundary=budget.check))
    require(type(entry) is dict and set(entry) == {'v', 'job', 'origins'} and type(entry['v']) is int
            and entry['v'] == 1 and entry['job'] == job and type(entry['origins']) is list and entry['origins'],
            D.REFUSED_DIGEST)
    previous = None
    for origin in entry['origins']:
        validate_origin(origin)
        mask = journal.archive.read(origin['mask'], boundary=budget.check)
        require(len(mask) == origin['input_tokens'] and set(mask) <= {0, 1} and sum(mask) == origin['actual_tokens']
                and (previous is None or origin['sequence'] == previous + 1), D.REFUSED_DIGEST)
        previous = origin['sequence']
    require(entry['origins'][-1]['job'] == job, D.REFUSED_DIGEST)
    return entry['origins']
