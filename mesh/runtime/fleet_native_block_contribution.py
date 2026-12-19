"""Signed v4 whole-owner FHE input over one original productive G record.

One node signature names all 16/17 physical expert rows. Productive tokens
occur once in that envelope. Exact main codec bytes remain separate bounded
CID reads; no sender sequence, EF, owner master or intake changes here. This
input is not a T2/T5 decision, E candidate, fold result or install authority.
"""
from copy import deepcopy
import math
import time

from mesh.control import schema as S
from mesh.control.native_training_policy import BLOCK_POLICY, validate
from mesh.runtime.committed_reads import CommittedReadCut, ReadBudget
from mesh.runtime.fleet_native_contribution import (
    MAX_PAYLOAD, MAX_RETAINED, MAX_RETAINED_BYTES, PART_BYTES,
    _certified_owner, _certified_row, _reply)
from mesh.runtime.fleet_native_decode import scoped
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


PREPARE = 'NativeBlockContributionPrepare'
READ = 'NativeBlockContributionRead'
PENDING = 'NativeBlockContributionPending'
OPERATIONS = frozenset((PREPARE, READ, PENDING))
KIND = 'native-owner-absolute-fhe-v1'
READ_FRAME_OVERHEAD = 256
READ_PART_OVERHEAD = 256


def selection(body, run, op):
    require(type(body) is dict and op in OPERATIONS and set(body) == {'block','sequence'} |
        ({'model'} if op == PREPARE else {'requests'} if op == READ else set()),D.REFUSED_BINDING)
    require(type(body['block']) is int and 0 <= body['block'] < 128 and
        type(body['sequence']) is int and 0 < body['sequence'] <= run['replay_window_keys'],D.REFUSED_BINDING)
    if op == PREPARE:
        require(type(body['model']) is bytes and 0 < len(body['model']) <= S.CONTROL_BYTES,D.REFUSED_BINDING)
    elif op == READ:
        require(type(body['requests']) is list and 0 < len(body['requests']) <= 32,D.REFUSED_BINDING)
        seen = set()
        for row in body['requests']:
            require(type(row) is dict and set(row) == {'cid','offset'} and ids.is_cid(row['cid']) and
                type(row['offset']) is int and 0 <= row['offset'] < MAX_PAYLOAD and
                row['offset'] % PART_BYTES == 0 and (row['cid'],row['offset']) not in seen,D.REFUSED_BINDING)
            seen.add((row['cid'],row['offset']))


def manifest(raw, run):
    """Closed input grammar; no numerical/authorization inference."""
    require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
    value = cbor.decode(raw)
    require(type(value) is dict and set(value) == {'v','kind',*S.binding_of(run),
        'participant_id','incarnation','block','sequence','rows'} and
        type(value['v']) is int and value['v'] == 1 and value['kind'] == KIND and
        S.binding_of(value) == S.binding_of(run) and ids.is_hex64(value['participant_id']) and
        type(value['incarnation']) is int and value['incarnation'] > 0,D.REFUSED_BINDING)
    selection({k:value[k] for k in ('block','sequence')},run,PENDING)
    expected = [(l,e) for l in range(22) for e in range(96) if (l*96+e)%128 == value['block']]
    require(type(value['rows']) is list and len(value['rows']) == len(expected),D.REFUSED_BINDING)
    for row,key in zip(value['rows'],expected,strict=True):
        require(type(row) is dict and set(row) == {'layer','expert','cid','size'} and
            type(row['layer']) is int and type(row['expert']) is int and
            (row['layer'],row['expert']) == key and ids.is_cid(row['cid']) and
            type(row['size']) is int and 0 < row['size'] <= MAX_PAYLOAD,D.REFUSED_BINDING)
    require(sum(row['size'] for row in value['rows']) <= MAX_RETAINED_BYTES,D.REFUSED_LIMIT)
    return value


def certified(cut, *, block, sequence):
    """Authenticate original work ONCE, encode EVERY original owner slot.

    Shared local parsing never survives this request. Every row retains the
    original sent decoder/norm, complete configuration, sequence, grant, G
    completion timestamp and exact full owner checkpoint. No authorization
    decision is reused by another operation.
    """
    require(type(cut) is CommittedReadCut and validate(cut._run) == BLOCK_POLICY,D.REFUSED_POLICY)
    selection(dict(block=block,sequence=sequence),cut._run,PENDING)
    context = _certified_owner(cut,block=block,sequence=sequence)
    state = context['state']
    expected = sorted((l,e) for b,l,e in state.geometry.slots if b == block)
    require(len(expected) in (16,17) and state.geometry.rank_count == 1 and
        len(state.geometry.slots) == 2112,D.REFUSED_POLICY)
    rows,objects,norms,total = [],{},[],0
    common = None
    first = None
    for layer,expert in expected:
        cut.budget.check();cut._check_current()
        row = _certified_row(context,layer=layer,expert=expert)
        metadata = row['metadata']
        unchanged = {k:v for k,v in metadata.items() if k not in ('payload_cid','payload_digest','norm')}
        require(common is None or common == unchanged,D.REFUSED_PREDECESSOR,
            'block FHE v1 requires one original base version across the complete owner share')
        common = unchanged
        if first is None:first = row
        payload = row['payload']
        cid = ids.cid(payload)
        require(cid not in objects,D.REFUSED_DUPLICATE)
        objects[cid] = payload
        total += len(payload)
        require(total <= MAX_RETAINED_BYTES,D.REFUSED_LIMIT)
        rows.append(dict(layer=layer,expert=expert,cid=cid,size=len(payload)))
        norms.append(cbor.from_f64be(metadata['norm']))
    root = cbor.encode(dict(v=1,kind=KIND,**cut.binding,participant_id=cut.participant_id,
        incarnation=cut.incarnation,block=block,sequence=sequence,rows=rows))
    manifest(root,cut._run)
    norm = math.sqrt(math.fsum(n*n for n in norms))
    require(math.isfinite(norm),D.REFUSED_DIGEST)
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    metadata = CONTRIBUTION.validate(dict(common,norm=cbor.f64be(norm),
        payload_cid=ids.cid(root),payload_digest=ids.sha256(root)))
    cut._participant_fences();cut._check_current();cut.budget.check()
    return dict(first,payload=root,metadata=metadata,objects=objects,initial_owner=context['initial_owner'])


def verify_packet(cut, signed, root, fetch):
    """Independent original G/T58/checkpoint and complete sent-row consumer.

    Successful verification authenticates this input, never a current E base,
    admission weight, candidate proof, publication or an installation.
    """
    require(type(cut) is CommittedReadCut and callable(fetch),D.REFUSED_AUTH)
    value = manifest(root,cut._run)
    require((value['participant_id'],value['incarnation']) ==
        (cut.participant_id,cut.incarnation),D.WRONG_INCARNATION)
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    member = cut.current_participant(cut.participant_id).value
    require(type(signed) is bytes and 0 < len(signed) <= S.CONTROL_BYTES,D.REFUSED_LIMIT)
    body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',signed,member['node_pubkey']).body_bytes)
    prepared = certified(cut,block=value['block'],sequence=value['sequence'])
    require(body == prepared['metadata'] and root == prepared['payload'],D.REFUSED_DIGEST)
    for row in value['rows']:
        cut.budget.check();cut._check_current()
        raw = fetch(row['cid'])
        require(type(raw) is bytes and len(raw) == row['size'] and ids.cid(raw) == row['cid'] and
            raw == prepared['objects'][row['cid']],D.REFUSED_DIGEST)
    cut._participant_fences();cut._check_current();cut.budget.check()
    return prepared


def _saved(saved, run):
    require(type(saved) is tuple and len(saved) == 5 and all(type(v) is bytes for v in saved[:4]) and
        0 < len(saved[0]) <= S.CONTROL_BYTES+256 and 0 < len(saved[1]) <= S.CONTROL_BYTES and
        0 < len(saved[2]) <= S.CONTROL_BYTES and 0 < len(saved[3]) <= MAX_RETAINED_BYTES+4096 and
        type(saved[4]) is int and saved[4] > 0,D.PAYLOAD_FORK)
    value = manifest(saved[2],run)
    reply,rows = cbor.decode(saved[1]),cbor.decode(saved[3])
    require(type(reply) is dict and set(reply) == {'signed','payload_cid','size','checkpoint_cid',
        'training_cid','state_digest','original_expiry_unix_ms'} and type(reply['signed']) is bytes and
        0 < len(reply['signed']) <= S.CONTROL_BYTES and type(reply['size']) is int and
        reply['size'] == len(saved[2]) and reply['payload_cid'] == ids.cid(saved[2]) and
        all(ids.is_cid(reply[k]) for k in ('checkpoint_cid','training_cid')) and
        type(reply['state_digest']) is bytes and len(reply['state_digest']) == 32 and
        type(reply['original_expiry_unix_ms']) is int and reply['original_expiry_unix_ms'] == saved[4] and
        type(rows) is list and len(rows) == len(value['rows']),D.PAYLOAD_FORK)
    objects = {}
    for row,raw in zip(value['rows'],rows,strict=True):
        require(type(raw) is bytes and len(raw) == row['size'] and ids.cid(raw) == row['cid'] and
            row['cid'] not in objects,D.PAYLOAD_FORK)
        objects[row['cid']] = raw
    return reply,objects


@scoped
def request(fleet, op, body, *, deadline, cancel):
    run = fleet.learner.run_object
    require(validate(run) == BLOCK_POLICY,D.REFUSED_POLICY)
    selection(body,run,op)
    budget = ReadBudget(deadline,cancel)
    budget.check();require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_window import qualified_owner,reader_for
    cut = read_grant_cut(fleet, budget, qualify=True)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    require(qualified_owner(reader_for(fleet,cut)) is True,D.REFUSED_CAPACITY)
    own = cut.ownership(body['block']).value
    require(own['state'] == 'ACTIVE' and (own['holder_pid'],own['holder_inc']) ==
        (fleet.learner.pid,fleet.learner.inc) and cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_TERM)
    def closing(expiry):
        cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
        require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
        require(time.time_ns()//1_000_000 < expiry,D.REFUSED_DEADLINE)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS trainer_native_block_contribution ('
            'block INTEGER,sequence INTEGER,request BLOB NOT NULL,reply BLOB NOT NULL,'
            'root BLOB NOT NULL,objects BLOB NOT NULL,expiry INTEGER NOT NULL,PRIMARY KEY(block,sequence))')
        key = body['block'],body['sequence']
        saved = db.execute('SELECT request,reply,root,objects,expiry FROM '
            'trainer_native_block_contribution WHERE block=? AND sequence=?',key).fetchone()
        reply,objects = (None,None) if saved is None else _saved(saved,run)
        if op == PENDING and saved is None:
            cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
            return dict(pending=[])
        original = None
        if op == PREPARE:
            original = cbor.encode(dict(body,deadline=cbor.f64be(deadline)))
            require(saved is None or saved[0] == original,D.PAYLOAD_FORK)
        else:require(saved is not None,D.RETRY_UNAVAILABLE)
        prepared = certified(cut,block=body['block'],sequence=body['sequence'])
        expiry = prepared['original_expiry_unix_ms']
        closing(expiry)
        if saved is not None:
            from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
            require(saved[2] == prepared['payload'] and objects == prepared['objects'] and saved[4] == expiry and
                CONTRIBUTION.decode(envelope.verify('trunk-contribution',reply['signed'],
                    fleet.learner.identity.node_pubkey).body_bytes) == prepared['metadata'] and
                reply == _reply(prepared,reply['signed']),D.PAYLOAD_FORK)
        if op == PENDING:
            closing(expiry);return dict(pending=[reply])
        if op == READ:
            available = dict(objects);available[ids.cid(saved[2])] = saved[2]
            parts,charge = [],READ_FRAME_OVERHEAD
            # Complete size/CID/offset preflight before copying any slice.
            for row in body['requests']:
                require(row['cid'] in available,D.REFUSED_DIGEST)
                raw = available[row['cid']]
                require(row['offset'] < len(raw),D.REFUSED_BINDING)
                charge += min(PART_BYTES,len(raw)-row['offset'])+READ_PART_OVERHEAD
                require(charge <= S.BULK_BYTES,D.REFUSED_LIMIT)
            for row in body['requests']:
                closing(expiry)
                raw = available[row['cid']]
                parts.append(dict(cid=row['cid'],offset=row['offset'],size=len(raw),
                    raw=raw[row['offset']:row['offset']+PART_BYTES]))
            result = dict(v=1,parts=parts)
            require(len(cbor.encode(result)) <= S.BULK_BYTES,D.REFUSED_LIMIT)
            closing(expiry);return result
        from mesh.runtime.fleet_native_pages import state
        actual = state(fleet.state_pages.assemble(body['model'],block=body['block'],
            deadline=deadline,cancel=cancel),run,body['block'])
        require(actual.to_bytes() == prepared['owner_state'].to_bytes(),D.REFUSED_DIGEST)
        closing(expiry)
        if saved is not None:return reply
        value = manifest(prepared['payload'],run)
        encoded = cbor.encode([prepared['objects'][r['cid']] for r in value['rows']])
        require(len(encoded) <= MAX_RETAINED_BYTES+4096,D.REFUSED_LIMIT)
        count,size = db.execute('SELECT COUNT(*),COALESCE(SUM(LENGTH(objects)),0) '
            'FROM trainer_native_block_contribution').fetchone()
        require(count < MAX_RETAINED and size+len(encoded) <= MAX_RETAINED_BYTES,D.REFUSED_LIMIT)
        closing(expiry)
        signed = envelope.sign('trunk-contribution',prepared['metadata'],fleet.learner.identity.seed)
        require(envelope.verify('trunk-contribution',signed,fleet.learner.identity.node_pubkey).body ==
            prepared['metadata'],D.REFUSED_SIGNATURE)
        reply = _reply(prepared,signed)
        closing(expiry)
        db.execute('INSERT INTO trainer_native_block_contribution VALUES (?,?,?,?,?,?,?)',
            (*key,original,cbor.encode(reply),prepared['payload'],encoded,expiry))
        closing(expiry)
        return deepcopy(reply)
