"""Native G training records imported by the original T58 source-copy CAS.

Only the separately signed training v2 policy selects this inventory. A source
copy retains the original completed-input, precommit and canonical-checkpoint
proof; it confers neither admission nor ownership. Consumers still need their
own current member/session/fence, T2/T5 and candidate-effect guards.
"""
from mesh.control import members as M, schema as S
from mesh.control.native_training_policy import MEMBER_HISTORY, SOURCE_POLICIES, validate
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D

PREFIX = 'native-training-source/'
SOURCE = S.Schema('native-training-source', (S.F('v', S.UINT), *S.context_fields(),
    S.F('participant_id', S.HEX64), S.POS_UINT('incarnation'), S.POS_UINT('sequence'),
    S.F('training_cid', S.CID), S.F('source_head_cid', S.CID), S.F('bundle_cid', S.CID),
    S.F('snapshot_cid', S.CID), S.F('source_vector_cid', S.CID),
    S.F('source_digest', S.DIGEST), *S.SOURCE_FIELDS), version=1)


def enabled(run):return type(run) is dict and run.get('native_training') in SOURCE_POLICIES


def destination(run, domain):
    return enabled(run) and (domain in ('ownership', 'services') or domain == 'members' and
        type(run.get('native_member_history')) is dict and type(run['native_member_history'].get('v')) is int and
        run['native_member_history'] == MEMBER_HISTORY)


def exports(run, domain, key):
    return destination(run, domain) and (
        key.startswith(PREFIX) or key.startswith('source/'+PREFIX))


def key_for(pid, inc, sequence):return S.rest('native-training-source', pid, inc, sequence)


def dependencies(value):
    SOURCE.validate(value)
    return S.dependency_vector_bytes(cbor.sorted_iarray([
        dict(cid=value[k], record=label) for k,label in (
            ('source_head_cid','control-head'), ('bundle_cid','head-bundle'),
            ('snapshot_cid','snapshot'), ('source_vector_cid','source-vector'),
            ('training_cid','native-training-record'))], ('cid',)))


def verify(raw, *, run, fetch, control_key, read_checkpoint=None, boundary=lambda: None):
    """Authenticate the immutable source, independent of current authority."""
    from mesh.data.native_training import key_for as original_key, validate_source
    require(type(run) is dict and validate(run) in SOURCE_POLICIES, D.REFUSED_POLICY)
    value = SOURCE.decode(raw)
    require(S.binding_of(value) == S.binding_of(run) and
        value['source_generation'] == value['sequence'] <= run['replay_window_keys'], D.REFUSED_BINDING)
    def blob(cid):
        data = fetch(cid)
        require(type(data) is bytes and ids.cid(data) == cid, D.REFUSED_DIGEST)
        require(len(data) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        return data
    head = S.CONTROL_HEAD.decode(envelope.verify('control-head',blob(value['source_head_cid']),control_key).body_bytes)
    bundle = S.HEAD_BUNDLE.decode(blob(value['bundle_cid']))
    require(S.binding_of(head) == S.binding_of(run) and head['head_bundle_cid'] == value['bundle_cid'] and
        head['seq'] == bundle['seq'] and bundle['snapshot_cid'] == value['snapshot_cid'] and
        bundle['source_vector_cid'] == value['source_vector_cid'], D.REFUSED_BINDING)
    # The signed head must name this exact RunObject, including v2 selection.
    run_signed = envelope.open_envelope(blob(head['run_object_cid']))
    require(S.RUN_OBJECTS.decode(run_signed['body']) == run, D.REFUSED_POLICY)
    snapshot = cbor.decode(blob(value['snapshot_cid']))
    S.snapshot_bytes(snapshot)
    require(len(snapshot) == bundle['snapshot_count'], D.REFUSED_RECEIPT)
    sources = cbor.decode(blob(value['source_vector_cid']))
    S.source_vector_bytes(sources)
    require({(e['domain'],e['partition']) for e in snapshot} <=
        {(s['domain'],s['partition']) for s in sources}, D.REFUSED_RECEIPT)
    for s in sources:
        require(s['lineage_id'] == run['lineage_id'] and ids.sha256(S.snapshot_bytes([
            e for e in snapshot if (e['domain'],e['partition']) == (s['domain'],s['partition'])])) == s['digest'],
            D.REFUSED_DIGEST)
    source, = [s for s in sources if (s['domain'],s['partition']) == ('grants','0')]
    require((source['revision'],source['digest']) ==
        (value['source_revision'],value['source_digest']), D.REFUSED_PREDECESSOR)
    selected = [e for e in snapshot if (e['domain'],e['partition'],e['k']) ==
        ('grants','0',original_key(value['participant_id'],value['incarnation'],value['sequence']))]
    require(len(selected) == 1 and selected[0]['row'] == blob(value['training_cid']), D.REFUSED_RECEIPT)
    validate_source(selected[0], run, snapshot, read_checkpoint=read_checkpoint or blob, boundary=boundary)
    require(cbor.decode(selected[0]['row'])['completed_unix_ms'] <= head['time_unix_ms'],D.REFUSED_RECEIPT)
    require(blob(value['dependencies']) == dependencies(value), D.REFUSED_DIGEST)
    return value, head, snapshot, sources, cbor.decode(selected[0]['row'])


def cursor_matches(cursor, value, run):
    require(cursor is not None and (cursor['source_partition'],cursor['source_lineage'],
        cursor['source_generation'],cursor['floor_generation'],cursor['source_revision'],
        cursor['source_digest'],cursor['dependencies']) ==
        ('0',run['lineage_id'],value['source_generation'],value['source_generation'],
         value['source_revision'],value['source_digest'],value['dependencies']), D.REFUSED_PREDECESSOR)


def validate_row(element, run, rows):
    """Cold grammar and owning cursor; full proof is a dependency consumer."""
    require(validate(run) in SOURCE_POLICIES and exports(run,element['domain'],element['k']) and
        element['partition'] == '0', D.REFUSED_POLICY)
    require(type(rows) is list and sum(e == element for e in rows) == 1, D.REFUSED_RECEIPT)
    cursor = element['k'].startswith('source/')
    name = element['k'][7:] if cursor else element['k']
    owning = [e for e in rows if (e['domain'],e['partition'],e['k']) ==
        (element['domain'],'0',name)]
    require(len(owning) == 1, D.REFUSED_RECEIPT)
    value = SOURCE.decode(owning[0]['row'])
    require(S.binding_of(value) == S.binding_of(run) and name == key_for(
        value['participant_id'],value['incarnation'],value['sequence']) and
        value['source_generation'] == value['sequence'] <= run['replay_window_keys'], D.REFUSED_BINDING)
    cursors = [e for e in rows if (e['domain'],e['partition'],e['k']) ==
        (element['domain'],'0','source/'+name)]
    require(len(cursors) == 1, D.REFUSED_RECEIPT)
    cursor_matches(M.PROJECTION_CURSOR.decode(cursors[0]['row']),value,run)


def import_source(copies, raw, *, source, control_key, source_authority, read_checkpoint=None, boundary=lambda: None):
    """Use the original elected source-proj, replay index, policy and receipt."""
    from mesh.control.heads import CommittedCopies
    require(type(copies) is CommittedCopies and destination(copies.ro, copies.p.domain) and copies.p.partition == '0' and
        (source['domain'],source['partition']) == ('grants','0') and callable(source_authority), D.REFUSED_POLICY)
    value,head,_,_,_ = verify(raw, run=copies.ro, fetch=copies.read_blob, control_key=control_key,
            read_checkpoint=read_checkpoint, boundary=boundary)
    key = key_for(value['participant_id'],value['incarnation'],value['sequence'])
    def closing(reads, tx, raw, src):
        require((src['generation'],src['revision'],src['decision_digest'],src['dependencies']) ==
            (value['source_generation'],value['source_revision'],value['source_digest'],value['dependencies']),
            D.REFUSED_BINDING)
        verify(raw, run=copies.ro, fetch=copies.read_blob, control_key=control_key,
            read_checkpoint=read_checkpoint, boundary=boundary)
        require(reads.get('policy') is not None and ids.cid(reads.get('policy').value) ==
            head['policy_cid'], D.REFUSED_POLICY)
        guards = source_authority()
        require(type(guards) is tuple and bool(guards), D.REFUSED_RECEIPT)
        tx.compares.extend(guards)
    return copies._import(key,raw,source,[],closing,immutable=True)


def export_dependencies(combined, *, run, add):
    if not enabled(run):return
    for row in combined:
        if destination(run, row['domain']) and row['k'].startswith(PREFIX):
            value = SOURCE.decode(row['row'])
            require(row['k'] == key_for(value['participant_id'],value['incarnation'],value['sequence']),
                D.REFUSED_BINDING)
            vector = add(value['dependencies'],'source-dependency-vector',dependencies(value))
            for dep in cbor.decode(vector):add(dep['cid'],dep['record'])


def validate_document(value, *, run, rows, read_checkpoint=None):
    from mesh.data.native_training import key_for as original_key, validate_source
    require(type(run) is dict and validate(run) in SOURCE_POLICIES and type(value) is dict and type(rows) is list and
        ids.is_hex64(value.get('participant_id')) and all(type(value.get(k)) is int and value[k] > 0
            for k in ('incarnation','sequence')),D.REFUSED_BINDING)
    validate_source(dict(domain='grants',partition='0',k=original_key(value['participant_id'],
        value['incarnation'],value['sequence']),row=cbor.encode(value)),run,rows,read_checkpoint=read_checkpoint)
