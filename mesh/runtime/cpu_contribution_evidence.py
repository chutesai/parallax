"""Retain original signed contribution input and its exact live native source.

Unpublished numerical pages are bound only by the original node signature.
They remain preparation bytes, with no E receipt, fold or install permission.
"""
import time

from mesh.control import schema as S
from mesh.runtime import fleet_state_pages as P
from mesh.runtime.accepted_cut_export import collect_attested,unpack_with_reads
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def checkpoint_reads(fleet, cut, export_cid):
    """Open this preparation's named checkpoint against the actual accepted head."""
    require(ids.is_cid(export_cid), D.REFUSED_BINDING)
    db = fleet.journal.db
    with _bounded_statements(db, cut.budget.deadline, cut.budget.cancel) as execute:
        exists = execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_causal_native'").fetchone()
        row = None if exists is None else execute(
            'SELECT head_cid,raw FROM trainer_causal_native WHERE export_cid=?', (export_cid,)).fetchone()
    require(row is not None and ids.cid(row[1]) == export_cid, D.REFUSED_RECEIPT)
    head, _, reads = unpack_with_reads(row[1])
    # The independent fold reader locates this exact checkpoint by both
    # identities. A damaged index cannot bind its authentic bytes to a head.
    require(row[0] == ids.cid(head), D.REFUSED_RECEIPT)
    require(row[0] == cut.head_cid, D.HEAD_BELOW_FLOOR)
    require(reads, D.REFUSED_RECEIPT, 'original native read evidence required')
    cut._participant_fences()
    cut._check_current()
    return reads


def collect_source(fleet, cut, payload, reads, *, deadline, cancel):
    """Bind the original native reads and physical input pages to the same cut."""
    value = S.CPU_TRAINED_CONTRIBUTION.decode(payload)
    run = cut._run
    require(S.binding_of(value) == cut.binding, D.WRONG_RUN)
    model = P.descriptor_schema(run).decode(value['model'])
    pages = []
    for cid in model['page_cids']:
        page = fleet.state_pages.read(cid, deadline=deadline, cancel=cancel)
        P.page_schema(run).decode(page)
        pages.append((cid, page))
    raw = collect_attested(cut, reads, extra_blobs=tuple(pages))
    cut._participant_fences()
    cut._check_current()
    require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
    return raw


def source(fleet,cut,payload,*,deadline,cancel,export_cid=None):
    if export_cid is None:
        reads=cut.exact_relay_transcripts()
    else:
        reads=checkpoint_reads(fleet,cut,export_cid)
    raw=collect_source(fleet,cut,payload,reads,deadline=deadline,cancel=cancel)
    if export_cid is None:
        # The supported implicit path has no earlier generic checkpoint.
        # Retain THESE already collected bytes as its read-only anchor, so
        # a live reader can follow the original input into E2 in order.
        # No new native read, encoding, signature or lifetime is created.
        db=fleet.journal.db
        cid=ids.cid(raw)
        with _bounded_statements(db, deadline, cancel) as execute:
            execute('CREATE TABLE IF NOT EXISTS trainer_causal_native '
                '(export_cid BLOB PRIMARY KEY,head_cid BLOB NOT NULL,raw BLOB NOT NULL)')
            prior=execute('SELECT raw FROM trainer_causal_native WHERE export_cid=?',(cid,)).fetchone()
            if prior is None:
                require(execute('SELECT COUNT(*) FROM trainer_causal_native').fetchone()[0]
                    < cut._run['retained_head_window'],D.REFUSED_LIMIT,'native causal retention full')
                execute('INSERT INTO trainer_causal_native VALUES (?,?,?)',(cid,cut.head_cid,raw))
            else:require(prior[0]==raw,D.PAYLOAD_FORK)
            cut._participant_fences();cut._check_current()
            require(time.monotonic()<deadline and not (cancel and cancel.is_set()),D.REFUSED_DEADLINE)
    return raw
