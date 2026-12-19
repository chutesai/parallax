"""Exact predecessor checkpoint fragments consumed by archived FAA transitions."""
from mesh.control.native_checkpoint_source import PART_BYTES
from mesh.control.native_faa_paging import checkpoint_anchors
from mesh.control.native_training_policy import PROGRESS
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D

RECORD = 'native-checkpoint-metadata-part'


def required_parts(rows, run, fetch):
    """Replay each published cumulative chain and retain only its digest-checked reads."""
    from mesh.data.native_training import progress, validate_source
    parts = {}
    def read(cid):
        if cid not in parts:
            raw = fetch(cid)
            require(type(raw) is bytes and 0 < len(raw) <= PART_BYTES and ids.cid(raw) == cid,
                    D.REFUSED_DIGEST, 'original checkpoint metadata fragment differs')
            parts[cid] = raw
        return parts[cid]

    if run is not None and checkpoint_anchors(run):
        for row in rows:
            if (row['domain'], row['partition']) == ('grants', '0') and row['k'].startswith(PROGRESS):
                if progress(cbor.decode(row['row']), run)['sequence'] > 1:
                    validate_source(row, run, rows, read_checkpoint=read)
    return parts


def reader(parts, run):
    """Index only the bounded fragment bytes supplied for this schema request."""
    require(type(parts) is list and type(run) is dict and checkpoint_anchors(run), D.REFUSED_POLICY)
    by_cid = {}
    for part in parts:
        require(type(part) is bytes and 0 < len(part) <= PART_BYTES, D.REFUSED_LIMIT)
        cid = ids.cid(part)
        require(cid not in by_cid, D.REFUSED_DUPLICATE)
        by_cid[cid] = part

    def get(cid):
        require(cid in by_cid, D.REFUSED_PREDECESSOR, 'checkpoint metadata absent from this head')
        return by_cid[cid]
    return get


def validate_inventory(rows, run, deps, fetch):
    declared = {dep['cid'] for dep in deps if dep['record'] == RECORD}
    if declared or (run is not None and checkpoint_anchors(run)):
        def read(cid):
            require(cid in declared, D.REFUSED_RECEIPT, 'missing checkpoint metadata dependency')
            return fetch(cid)
        require(required_parts(rows, run, read).keys() == declared, D.REFUSED_RECEIPT,
                'checkpoint metadata inventory differs from the productive source')
