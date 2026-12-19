"""Signed successor grammar and exact original G checkpoint predecessors.

V1 numerical work remains initial-only. V2 permits a consecutive operation
from an already committed complete checkpoint, under current qualification,
owner assignment, fences and policy. This is never an E/I install permission.
"""
from mesh.control import schema as S, txn as T
from mesh.control.native_numerical_policy import CHAIN_POLICY
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def enabled(run):
    from mesh.control.native_work_codec import enabled as compact
    return run.get('native_numerical_work') == CHAIN_POLICY or compact(run)


def reference(value, sequence):
    require(type(sequence) is int and sequence > 0, D.REFUSED_BINDING)
    if sequence == 1:
        require(type(value) is bytes and value == b'', D.REFUSED_PREDECESSOR)
    else:
        require(type(value) is dict and set(value) == {'sequence', 'record_cid'} and
            type(value['sequence']) is int and value['sequence'] == sequence-1 and
            ids.is_cid(value['record_cid']), D.REFUSED_PREDECESSOR)
    return value


def names(pid, inc, sequence):
    return [S.rest('native-canonical-checkpoint', pid, inc, sequence),
        *['op/'+T.q_key(op, pid, inc, sequence) for op in
            ('native-verification-issue', 'native-verification-complete', 'native-checkpoint')]]


def accepted(cut, job):
    """Same accepted cut as the new work; never a local archive observation."""
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut,D.REFUSED_AUTH)
    require(enabled(cut._run) and job['v'] == 3, D.REFUSED_POLICY)
    ref = reference(job['predecessor'], job['sequence'])
    if job['sequence'] == 1:return None
    from mesh.control.native_checkpoint_source import source
    pid, inc = job['participant_id'], job['incarnation']
    keys = names(pid, inc, ref['sequence'])
    rows = {k:raw for (d,p,k),raw in cut._rows.items() if (d,p) == ('grants','0')}
    value, observed = source(rows, cut._run, participant_id=pid, incarnation=inc,
        sequence=ref['sequence'])
    require(ids.cid(rows[keys[0]]) == ref['record_cid'], D.REFUSED_PREDECESSOR)
    from mesh.control import native_replay_job as J
    from mesh.wire import envelope
    previous = J.job(envelope.open_envelope(cbor.decode(value['request'])['job'])['_body'], cut._run)
    require(all(previous[k] == job[k] for k in
        ('participant_id','incarnation','capacity_class','package_digest','source','run_object_cid')) and
        job['batch']['batch_id'] == previous['batch']['batch_id']+1,
        D.REFUSED_PREDECESSOR, 'successor must keep its exact original subject, class and source')
    _fifo(cut, previous['batch']['samples'][-1], job['batch']['samples'][0])
    return dict(value=value, observed=observed, rows={k:rows[k] for k in keys},
        raw=rows[keys[0]])


def _fifo(cut, last, first):
    """Require the next original FIFO sample, including part/range edges."""
    manifest = cut.corpus_manifest()
    old, new = (cut.issued_range(r['range_id']) for r in (last, first))
    parts = manifest.parts(old['visit_interval'])
    same = last['range_id'] == first['range_id']
    if same and last['part'] == first['part']:
        require(first['sample'] == last['sample']+1, D.REFUSED_PREDECESSOR)
        return
    require(last['sample']+1 == parts[last['part']]['tokens']//4096 and first['sample'] == 0,
        D.REFUSED_PREDECESSOR)
    if same:
        require(first['part'] == last['part']+1, D.REFUSED_PREDECESSOR)
    else:
        old_end, new_start = parts[-1], manifest.parts(new['visit_interval'])[0]
        next_part = old_end['tile_part']+1
        tile_end = next_part == len(manifest.tile(old_end['tile_index'])['part_tokens'])
        require(last['part']+1 == len(parts) and first['part'] == 0 and
            new['request_seq'] == old['request_seq']+1 and
            (new_start['tile_index'],new_start['tile_part']) ==
                (old_end['tile_index']+int(tile_end),0 if tile_end else next_part) and
            (old['participant_id'],old['incarnation']) ==
                (new['participant_id'],new['incarnation']), D.REFUSED_PREDECESSOR)


def pin(authority, execution, tx, reads, predecessor):
    """Compare all four original G rows at the successor CAS revision."""
    if predecessor is None:return
    home = S.Partition(authority.ro['run_id'], 'grants')
    versions = predecessor.get('_versions')
    received = {}
    for key, raw in predecessor['rows'].items():
        actual, _ = authority.store.get(home.key(key), revision=reads.revision)
        require(actual is not None and actual.value == raw, D.REFUSED_PREDECESSOR)
        require(versions is None or versions[key] == actual.mod_revision,D.REFUSED_PREDECESSOR,
            'an original predecessor version changed during this retained operation')
        # This NEW policy's four predecessor rows are read at one MVCC
        # revision and their exact accepted bytes are checked immediately
        # above. Positive MOD equality at CAS preserves that exact version:
        # etcd cannot change/delete/recreate a value without changing MOD.
        # Thus VALUE==raw is implied, including ABA, without spending four
        # redundant operations above the original 100-operation ceiling.
        # No pre-existing native/CPU guard is removed or rewritten.
        require(type(actual.mod_revision) is int and actual.mod_revision > 0, D.REFUSED_PREDECESSOR)
        received[key] = actual.mod_revision
        tx.compares.extend(T.Txn(home).mod(key,actual.mod_revision).compares)
    # T.commit may rebuild after a definitely failed CAS. Keep THIS original
    # preparation's versions; an ABA must not acquire fresh source authority
    # during recovery of that same operation/deadline.
    if versions is None:predecessor['_versions'] = received
