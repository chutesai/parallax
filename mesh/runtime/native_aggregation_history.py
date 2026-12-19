"""Retain the original screened-set inputs for another native head publisher."""
from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def path(record):
    return S.rest('native-aggregation-history', record['object_id'], record['round_id'])


def retain(tx, record, *, dependencies, accepted, replay):
    raw = cbor.encode([dependencies, accepted, replay])
    contents(record, raw)
    key = path(record)
    tx.absent(key).put(key, raw)


def contents(record, raw):
    rows = cbor.decode(raw)
    keys = ('dependencies', 'accepted_set_cid', 'replay_history_cid')
    require(type(rows) is list and len(rows) == len(keys) and
            all(type(blob) is bytes and ids.cid(blob) == record[key]
                for key, blob in zip(keys, rows)), D.REFUSED_DIGEST)
    return rows


def read(store, partition, record, *, fetch=None):
    row, _ = store.get(partition.key(path(record)))
    if row is None and fetch is not None:
        keys = ('dependencies', 'accepted_set_cid', 'replay_history_cid')
        original = [fetch(record[key]) for key in keys]
        require(all(type(blob) is bytes for blob in original), D.RETRY_UNAVAILABLE)
        return contents(record, cbor.encode(original))
    require(row is not None and row.version == 1 and row.lease == 0 and
            row.create_revision == row.mod_revision, D.REFUSED_RECEIPT)
    return contents(record, row.value)
