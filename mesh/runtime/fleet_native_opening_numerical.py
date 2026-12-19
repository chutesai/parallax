"""Derive the first physical numerical input from the certified export and verified first E."""
import hashlib

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


POLICY = dict(v=4, mode='certified-native-first-install-checkpoint-recompute-v4')
RECORDS_PER_GROUP = 1024


def enabled(run):
    return run.get('native_numerical_work') == POLICY


def head(cut, pid, inc):
    owners = [row for row in cut._run['native_initialization']['owners']
              if (row['participant_id'], row['incarnation']) == (pid, inc)]
    require(len(owners) == 1, D.REFUSED_ROLE)
    block = owners[0]['block']
    # This read replays the original independent W6, E and both replica receipts.
    record = cut.head(block)
    require((record.value['term'], record.value['fold_seq']) == (1, 1), D.REFUSED_PREDECESSOR)
    return record


def pin_head(store, tx, revision, record):
    """Keep the verified historical row's physical version through the G or inbox effect."""
    from mesh.control import txn as T
    partition = S.Partition(tx.p.run_id, 'ownership', record.proof.partition)
    key = S.rest('head', record.value['block'])
    row, _ = store.get(partition.key(key), revision=revision)
    require(row is not None and row.value == record.raw and row.mod_revision <= record.proof.revision,
            D.REFUSED_PREDECESSOR)
    pin = T.Txn(partition).row(key, row)
    tx.compares.extend(pin.compares)


def mlx_records(writer, session):
    """Retain only the cold header and ordered record descriptors in the original export."""
    from mesh.participant.backends.mlx_state import stream_checkpoint
    from mesh.participant.backends.mlx_native.session import ResidentSession
    from mesh.runtime.fleet_native_publish import NativeExportWriter
    from mesh.runtime.fleet_native_replay_archive import MAX_RECORDS
    require(type(writer) is NativeExportWriter and type(session) is ResidentSession, D.REFUSED_BINDING)
    from mesh.control.native_checkpoint_policy import owner_metadata
    group, groups = [], []
    header_cid = None
    def visit(record):
        nonlocal header_cid
        if record.name == 'header':
            owner_metadata(unpack(record.payload)['owner'], session.owner.run)
            header_cid = writer.add(record.payload)
        else:
            require(len(groups)*RECORDS_PER_GROUP+len(group)+1 < MAX_RECORDS, D.REFUSED_LIMIT)
            group.append((record.name, len(record.payload), ids.sha256(record.payload)))
            if len(group) == RECORDS_PER_GROUP:
                groups.append(writer.value(tuple(group)))
                group.clear()
    from mesh.participant.backends.mlx_native.research_loader import LOCK
    from mesh.runtime.fleet_native_bookkeeping import physical, FIELDS
    with LOCK:
        require(session.counters['steps'] == session.counters['productive_tokens'] == session.window.microsteps == 0,
                D.REFUSED_PREDECESSOR)
        require(physical(session) == {k:session.warm[k] for k in FIELDS}, D.REFUSED_DIGEST)
        observed = stream_checkpoint(session, visit)
    if group:
        groups.append(writer.value(tuple(group)))
    return writer.value(dict(v=1, header_cid=header_cid, groups=tuple(groups), count=observed.records-1)), observed.root


def _mlx_roots(run, witness, read_value, original_globals, lineage, block):
    from mesh.runtime.fleet_native_replay_archive import MAX_RECORDS
    require(type(witness) is dict and set(witness) == {'v', 'header_cid', 'count', 'groups'}
            and type(witness['v']) is int and witness['v'] == 1 and ids.is_cid(witness['header_cid'])
            and type(witness['count']) is int and 0 < witness['count'] < MAX_RECORDS
            and type(witness['groups']) is tuple
            and len(witness['groups']) == (witness['count']+RECORDS_PER_GROUP-1)//RECORDS_PER_GROUP
            and all(ids.is_cid(cid) for cid in witness['groups']), D.REFUSED_BINDING)
    header = read_value(witness['header_cid'])
    from mesh.control.native_checkpoint_policy import owner_metadata
    owner, warm = owner_metadata(header['owner'], run), header['warm']
    require(owner['block'] == block and owner['globals'] == original_globals and
            warm['publication_lineage'] == original_globals['publication_lineage'], D.REFUSED_DIGEST)
    changed = dict(header, owner=dict(owner, globals=dict(original_globals, publication_lineage=lineage)),
                   warm=dict(warm, publication_lineage=lineage))
    def start(value):
        raw = pack(value)
        return hashlib.sha256(pack(('header', len(raw), ids.sha256(raw))))
    cold, installed = start(header), start(changed)
    seen = {'header'}
    for i, cid in enumerate(witness['groups']):
        group = read_value(cid)
        require(type(group) is tuple and len(group) == min(RECORDS_PER_GROUP, witness['count']-i*RECORDS_PER_GROUP),
                D.REFUSED_BINDING)
        for row in group:
            require(type(row) is tuple and len(row) == 3, D.REFUSED_BINDING)
            name, length, checksum = row
            require(type(name) is str and name not in seen and type(length) is int and 0 < length <= (4 << 20)+4096
                    and type(checksum) is bytes and len(checksum) == 32, D.REFUSED_BINDING)
            seen.add(name)
            raw = pack(row)
            cold.update(raw)
            installed.update(raw)
    return cold.digest(), installed.digest()


def projected(run, certificate, source, read_value, block, first_head):
    """Prove the cold preimage, then change only its two physical lineage copies."""
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    h = HEAD.decode(first_head)
    require((h['block'], h['term'], h['fold_seq']) == (block, 1, 1), D.REFUSED_PREDECESSOR)
    lineage = cbor.encode(dict(**S.binding_of(run), block=block, head_digest=ids.sha256(first_head), term=1, fold_seq=1))
    return _checkpoint(run, certificate, source, read_value, block, lineage)


def _checkpoint(run, certificate, source, read_value, block, lineage):
    from mesh.runtime.fleet_native_numerical import SPARK, MLX, validate
    cold = validate(certificate['observation'])
    require(cold['steps'] == cold['productive_tokens'] == cold['microsteps'] == 0, D.REFUSED_PREDECESSOR)
    desc = source['descriptor']
    original = read_value(desc['owner_state'])
    require(original['block'] == block, D.REFUSED_BINDING)
    if lineage is None:
        lineage = original['globals']['publication_lineage']
    if cold['format'] == SPARK:
        require(desc['kind'] == 'spark-main-v2', D.REFUSED_POLICY)
        manifest = dict(read_value(desc['checkpoint']))
        require('elapsed_ns' in manifest and manifest['steps'] == manifest['tokens'] == 0, D.REFUSED_PREDECESSOR)
        del manifest['elapsed_ns']
        require(ids.sha256(pack(manifest)) == cold['digest'], D.REFUSED_DIGEST)
        state = manifest['state']
        ledger, owner = state['owner_ledger'], state['native_owner_readback']
        require(owner['block'] == block and ledger['binding'] == owner['binding'] == S.binding_of(run) and
                ledger['blocks'][block] == owner['globals'] == original['globals'], D.REFUSED_DIGEST)
        changed = dict(original['globals'], publication_lineage=lineage)
        state = dict(state, owner_ledger=dict(ledger, blocks={**ledger['blocks'], block:changed}),
                     native_owner_readback=dict(owner, globals=changed))
        digest = ids.sha256(pack(dict(manifest, state=state)))
    else:
        require(cold['format'] == MLX and desc['kind'] == 'mlx-main-v2', D.REFUSED_POLICY)
        witness = read_value(certificate['opening_records_cid'])
        actual, digest = _mlx_roots(run, witness, read_value, original['globals'], lineage, block)
        require(actual == cold['digest'], D.REFUSED_DIGEST)
    return dict(cold, digest=digest)


def export_checkpoint(run, *, participant_id, incarnation, capacity_class, block, source_cid, fetch,
                      observation, opening_records_cid=None):
    """Prepare the secondary learner's unsigned roster entry from its actual cold export."""
    from mesh.control.native_learner_roster import validate_checkpoint
    from mesh.runtime.fleet_native_artifacts import validate_export
    from mesh.runtime.fleet_native_initial import payload
    from mesh.runtime.fleet_native_objects import checked
    require(type(block) is int and 0 <= block < 128 and ids.is_cid(source_cid), D.REFUSED_BINDING)
    source = validate_export(unpack(checked(fetch, source_cid)), run=run, participant_id=participant_id,
                             incarnation=incarnation, capacity_class=capacity_class)
    checkpoint = dict(source=source_cid, observation=observation)
    if opening_records_cid is not None:
        checkpoint['opening_records_cid'] = opening_records_cid
    validate_checkpoint(checkpoint, capacity_class)
    original = _checkpoint(run, checkpoint, source, lambda key: payload(source, key, fetch), block, None)
    require(original == observation, D.REFUSED_DIGEST)
    return dict(participant_id=participant_id, incarnation=incarnation, capacity_class=capacity_class,
                checkpoint=checkpoint)


def baseline(cut, job, certificate, record):
    from mesh.runtime.fleet_native_artifacts import validate_export
    from mesh.runtime.fleet_native_initial import payload
    require(certificate['source'] == job['source'] and job['sequence'] == 1, D.REFUSED_PREDECESSOR)
    source = validate_export(unpack(cut.blob(job['source'])), run=cut._run, **{k:job[k] for k in
                             ('participant_id', 'incarnation', 'capacity_class')})
    result = projected(cut._run, certificate, source, lambda cid:payload(source, cid, cut.blob),
                       record.value['block'], record.raw)
    cut._participant_fences()
    cut._check_current()
    return result


def cold_input(run, cert, pid, inc, cid, capacity_class):
    """Select a physical restore basis from the original certification or signed learner roster."""
    if capacity_class == cert['capacity_class']:
        rows = [row for row in cert['initial_states'] if
                (row['participant_id'], row['incarnation'], row['source']) == (pid, inc, cid)]
    else:
        roster = run.get('native_learner_roster', {})
        require(roster.get('v') == 2, D.REFUSED_POLICY)
        rows = [row['checkpoint'] for row in roster['learners'] if
                (row['participant_id'], row['incarnation'], row['capacity_class']) == (pid, inc, capacity_class)
                and row['checkpoint']['source'] == cid]
    require(len(rows) == 1, D.REFUSED_RECEIPT)
    return rows[0]


def released_checkpoint(cut, cid, source, record):
    """Project the signed initializer onto the verified first owner publication."""
    from mesh.control.native_learner_roster import admit
    from mesh.control.native_numerical_policy import certification
    from mesh.runtime.fleet_native_initial import payload

    run = cut._run
    require(enabled(run), D.REFUSED_POLICY)
    pid, inc = cut.participant_id, cut.incarnation
    admit(run, pid, inc)
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    cert = certification(run, cut.blob(run['recompute_policy']['certification_cid']))
    checkpoint = cold_input(run, cert, pid, inc, cid, source['capacity_class'])
    return projected(run, checkpoint, source, lambda key: payload(source, key, cut.blob),
                     record.value['block'], record.raw)


def checkpoint_source(cut, cid, source, body):
    """Resolve this learner's signed numerical checkpoint on the released first E."""
    require(type(body) is dict and set(body) == {'v', 'source', 'source_head_cid', 'head_digest'}
            and type(body['v']) is int and body['v'] == 7 and body['source'] == cid
            and body['source_head_cid'] == cut.head_cid and type(body['head_digest']) is bytes
            and len(body['head_digest']) == 32, D.REFUSED_BINDING)
    record = head(cut, cut.participant_id, cut.incarnation)
    require(ids.sha256(record.raw) == body['head_digest'], D.REFUSED_PREDECESSOR)
    expected = released_checkpoint(cut, cid, source, record)
    return dict(source=cid, source_head_cid=cut.head_cid, head_digest=body['head_digest'], observation=expected)


def read_checkpoint(request, source, source_head_cid, first_head):
    from mesh.runtime.fleet_native_numerical import validate
    identity = dict(source=source, source_head_cid=source_head_cid, head_digest=ids.sha256(first_head))
    reply = request('NativeSourceRead', dict(v=7, **identity))
    require(type(reply) is dict and set(reply) == {*identity, 'observation'} and
            all(reply[key] == value for key, value in identity.items()), D.REFUSED_BINDING)
    return validate(reply['observation'])


def verify_checkpoint(bootstrap, backend):
    """Read the complete restored backend before handing it to the trainer."""
    from mesh.participant.backends.mlx import MLXParticipant
    from mesh.participant.backends.spark import SparkAttachment
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.fleet_native_numerical import capture

    require(bootstrap._active and type(backend) in (SparkAttachment, MLXParticipant) and
            (backend.bootstrap if type(backend) is SparkAttachment else backend._bootstrap) is bootstrap,
            D.REFUSED_BINDING)
    budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
    original = bootstrap.check()
    require(original['run_status'] == 'TRAINING' and original['head'], D.REFUSED_STATE)
    expected = read_checkpoint(bootstrap.request, bootstrap.source, original['source_head_cid'], original['head'])
    observed = capture(backend, boundary=budget.check)
    require(observed == expected, D.REFUSED_DIGEST)
    current = bootstrap.check()
    require(current['source_head_cid'] == original['source_head_cid'] and current['head'] == original['head'],
            D.HEAD_BELOW_FLOOR)
    budget.check()
    return observed


def install(owner, artifacts, block, first_head, boundary):
    """Reproduce the real step-zero installation on the isolated physical owner."""
    from mesh.runtime.fleet_native_state import pin
    from mesh.runtime.backbone.dyn_handlers.publication import HEAD
    parsed = HEAD.decode(first_head)
    require((parsed['block'], parsed['term'], parsed['fold_seq']) == (block, 1, 1), D.REFUSED_PREDECESSOR)
    original = artifacts.read_value(artifacts.value['descriptor']['owner_state'])
    boundary()
    cold = owner.capture_initial_block(block)
    require(original['block'] == cold.block == block and cold.state_digest == original['state_digest'],
            D.REFUSED_DIGEST)
    expected = pin(cold, artifacts.run, first_head)
    boundary()
    installed = owner.install_block(expected, head_bytes=first_head, expected_digest=expected.state_digest)
    require(installed.to_bytes() == expected.to_bytes(), D.REFUSED_DIGEST)
    boundary()
