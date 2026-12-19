"""G-certified native owner factors -> original FHE codec and node envelope.

Only separately signed native_training v3 selects this preparation grammar.
Sequence is the original G training sequence, and the FHE wall stamp is its
original completion time. The signed class recipe selects the codec and all
its operands, including received error feedback. No live bridge, residual,
sequence, owner master or intake is modified. E must still independently
authenticate T2/T5, the current numerical base, accepted set and durability.
"""
import time

from mesh.control import members as M, schema as S
from mesh.control.native_training_policy import CONTRIBUTION_POLICY, CONTRIBUTION_POLICIES, validate
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats import adapters as A, tensors as V
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


PREPARE = 'NativeContributionPrepare'
READ = 'NativeContributionRead'
PENDING = 'NativeContributionPending'
PART_BYTES = 512 << 10
MAX_PAYLOAD = 2 << 20
MAX_RETAINED = 32
MAX_RETAINED_BYTES = 32 << 20


def _selection(body, run, *, reading=False, pending=False):
    require(type(body) is dict and set(body) == {'block','layer','expert','sequence'} |
        ({'payload_cid','offset'} if reading else set() if pending else {'model'}), D.REFUSED_BINDING)
    require(all(type(body[k]) is int and 0 <= body[k] < n for k,n in
        (('block',128),('layer',22),('expert',96))) and
        type(body['sequence']) is int and 0 < body['sequence'] <= run['replay_window_keys'] and
        body['block'] == (body['layer']*96+body['expert']) % 128, D.REFUSED_BINDING)
    if reading:
        require(ids.is_cid(body['payload_cid']) and type(body['offset']) is int and
            0 <= body['offset'] < MAX_PAYLOAD and body['offset'] % PART_BYTES == 0,D.REFUSED_BINDING)
    elif not pending:require(type(body['model']) is bytes and 0 < len(body['model']) <= S.CONTROL_BYTES,D.REFUSED_BINDING)


def _tensor(value):
    import torch
    require(type(value) is V.TensorBytes and value.dtype in
        ('float32','bfloat16','int8','int64','bool'),D.REFUSED_BINDING)
    return torch.frombuffer(bytearray(value.data),dtype=getattr(torch,value.dtype)).reshape(value.shape)


def _integer(value):
    from mesh.participant.backends.mlx_native.owner_round import integer
    return integer(value)


def _recipe(cut, original, row):
    from mesh.runtime.fleet_native_initial import payload
    from mesh.runtime.fleet_native_owner_decode import owner_recipe, spark_coordinates
    from mesh.runtime.fleet_native_recipe import check_digest
    capacity = original['capacity_class']
    recipe_cid, config, epoch = owner_recipe(original, cut.blob)
    check_digest(recipe_cid, cut._run['model']['recipe_cid'], capacity,
                 lambda cid: payload(original, cid, cut.blob))
    if capacity == 'spark-gb10-128':
        composer, epoch = spark_coordinates(original, cut.blob)
    else:
        composer = row.block
    require(type(composer) is int and composer == row.block and type(epoch) is int and epoch >= 0,
        D.REFUSED_BINDING)
    member = cut.current_participant(cut.participant_id).value
    require(member['composer_count'] == 1 and member['composer_base'] == composer,D.REFUSED_BINDING)
    return config, composer, epoch


def _certified_owner(cut, *, block, sequence):
    """Pure original signed G/checkpoint -> exact main encoded row.

    This is an input producer, never a head/qualification/weight/installation
    capability. Its caller must additionally authorize current owner identity
    and physical capture before signing; E/F still own their effect guards.
    """
    from mesh.runtime.committed_reads import CommittedReadCut
    from mesh.runtime.fleet_native_owner_capture import checkpoint_owner
    from mesh.control import native_training_source as N
    from mesh.data.native_training import key_for,validate_source,verify_report
    require(type(cut) is CommittedReadCut and validate(cut._run) in CONTRIBUTION_POLICIES,D.REFUSED_POLICY)
    require(type(block) is int and 0 <= block < 128 and type(sequence) is int and
        0 < sequence <= cut._run['replay_window_keys'],D.REFUSED_BINDING)
    cut.budget.check();cut._check_current()
    pid,inc = cut.participant_id,cut.incarnation
    key = key_for(pid,inc,sequence)
    training = cut.record('grants',key,cbor).raw
    entries = [dict(domain=d,partition=p,k=k,row=raw) for (d,p,k),raw in cut._rows.items()]
    validate_source(dict(domain='grants',partition='0',k=key,row=training),cut._run,entries,
        read_checkpoint=cut.blob, boundary=cut.budget.check)
    record = cbor.decode(training)
    report,_,_,_,job,_ = verify_report(record['report'],cut)
    require(record['productive_unmasked_tokens'] == report['actual_tokens'] > 0 and
        report['optimizer_committed'] and report['after']['microsteps'] == 0,D.REFUSED_PREDECESSOR)
    source = cut.record('ownership',N.key_for(pid,inc,sequence),N.SOURCE)
    cursor = cut.record('ownership','source/'+N.key_for(pid,inc,sequence),
        M.PROJECTION_CURSOR).value
    N.cursor_matches(cursor,source.value,cut._run)
    value,_,_,_,copied = N.verify(source.raw,run=cut._run,fetch=cut.blob,
        control_key=lambda kid:cut.keeper.trust.control_service_key(cut.binding['lineage_id'],kid))
    require(value['training_cid'] == ids.cid(training) and copied == record,D.REFUSED_RECEIPT)
    state,base,original,checkpoint,observed,assignment = checkpoint_owner(cut,block=block,sequence=sequence)
    require(report['after'] == observed['after'] and report['checkpoint_cid'] ==
        ids.cid(cut._rows['grants','0',S.rest('native-canonical-checkpoint',pid,inc,sequence)]),D.REFUSED_DIGEST)
    config,composer,epoch = _recipe(cut,original,state)
    digest = state.state_digest
    # Every numerical input outside the immutable state must match. Current
    # G, T58, receipt, source, policy, assignment and live checks run above
    # for each request and per-slot policy/geometry checks still run below.
    codec_inputs = (digest, ids.sha256(V.pack(config)), cut._run['run_id'], block, composer, epoch,
                    sequence, report['after']['steps'], record['completed_unix_ms'])
    return dict(cut=cut,block=block,sequence=sequence,state=state,initial_owner=base,state_digest=digest,codec_inputs=codec_inputs,
        slot=A.block_slot_reader(state),report=report,record=record,
        job=job,training=training,config=config,composer=composer,epoch=epoch,assignment=assignment)


def _encode_slot(row, bank, config, base_version, *, layer, expert, run_id, epoch, composer, sequence,
                 source_step, completed_ms):
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum
    import torch
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.participant.backends.mlx_native.codec import encode
    factors = {native:row['adapter_weights'][main] for main,native in
        zip(('a_up','b_up','a_dn','b_dn'),('up_A','up_B','dn_A','dn_B'),strict=True)}
    checksum = federated_expert_state_checksum(torch.cat([_tensor(bank[n]).reshape(-1) for n in ('t_up','t_dn')]),
        torch.cat([_tensor(bank[n]).reshape(-1) for n in ('a_up','a_dn')]),None,
        scale_version=_integer(row['fold_cadence']['scale_versions']))
    codec = config['factor_wire_format']
    residual = (_tensor(row['fold_cadence']['factor_wire_residual']) if
        codec == 'hq4' and config['factor_wire_error_feedback'] else None)
    encoded = encode(factors,rank=config['rank'],width=bank['t_up'].shape[1],hidden=bank['t_up'].shape[0],
        codec=codec,error_feedback=residual,metadata=dict(run_id=run_id,membership_epoch=epoch,
            key=ExpertStateKey(layer,expert),composer_id=composer,base_version=base_version,
            snapshot_sequence=sequence,source_step=source_step,
            assignment_count=_integer(row['fold_cadence']['assignment_counts']),
            total_assignment_count=_integer(row['fold_cadence']['total_assignment_counts']),
            block_size=config['factor_wire_block_size'] if codec in ('hq4','i8') else 1,
            rotation_seed=config['factor_wire_rotation_seed'],base_checksum=checksum,
            source_wall_ms=completed_ms,adapter_scaling=config['adapter_scaling']))
    payload = encoded.artifact.to_bytes()
    require(0 < len(payload) <= MAX_PAYLOAD,D.REFUSED_LIMIT)
    # Use the ORIGINAL sent decoder and measured norm, not local FP32 factors.
    from mesh.runtime.fleet_owner import evidence_norm
    return payload, evidence_norm(payload)


def _certified_row(context, *, layer, expert):
    """One exact row within this request's already authenticated full owner.

    The context is local implementation state, never a wire input or retained
    authorization. Its caller checks the same cut before and after every row.
    """
    cut,block,sequence = (context[k] for k in ('cut','block','sequence'))
    _selection(dict(block=block,layer=layer,expert=expert,sequence=sequence,model=b'checked'),cut._run)
    cut.budget.check();cut._check_current()
    state,report,record,job,training,config,composer,epoch,assignment = (
        context[k] for k in ('state','report','record','job','training','config','composer','epoch','assignment'))
    pid,inc = cut.participant_id,cut.incarnation
    row = context['slot'](layer,expert)
    require(row['optimizer_moments']['config'] == config and config['factor_wire_semantics'] == 'absolute' and
        config['persistent_heads'] is True and row['fold_cadence']['policy'] is None and
        row['optimizer_moments']['rewarm'] is None and
        not row['restart_book']['pending_anchor_resync'] and not row['restart_book']['reset_incomplete'],
        D.REFUSED_POLICY,'native ordinary capture cannot omit delta/reset/box/token-clock settlement')
    bank = row['publication_lineage']['bank']
    require(set(bank) == {'t_up','t_dn','a_up','a_dn'} and
        row['adapter_weights']['a_up'].shape == (config['rank'],bank['t_up'].shape[1]) and
        row['adapter_weights']['a_dn'].shape == (config['rank'],bank['t_dn'].shape[1]),D.REFUSED_BINDING)
    require(all(not t.data for n,t in row['adapter_weights'].items() if n.startswith('carry_')),
        D.REFUSED_POLICY,'ordinary native FHE cannot discard carry state')
    base_version = _integer(row['fold_cadence']['base_versions'])
    from mesh.runtime.fleet_native_owner_decode import encoded_slot
    source_step, completed_ms = report['after']['steps'], record['completed_unix_ms']
    payload, norm = encoded_slot(context['codec_inputs'], (layer, expert), lambda:
        _encode_slot(row, bank, config, base_version, layer=layer, expert=expert, run_id=cut._run['run_id'],
                     epoch=epoch, composer=composer, sequence=sequence, source_step=source_step,
                     completed_ms=completed_ms))
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    # The job's original batch coordinates name the actual completed G grant.
    samples = job['batch']['samples']
    require(type(samples) is list and samples and all(ids.is_hex32(s['range_id']) for s in samples),D.REFUSED_RECEIPT)
    metadata = CONTRIBUTION.validate(dict(v=1,**cut.binding,participant_id=pid,incarnation=inc,frag=block,
        version=base_version+1,base_version=base_version,sequence=sequence,actual_tokens=report['actual_tokens'],
        grant_id=samples[-1]['range_id'],staleness=0,rng_context=report['after']['digest'],
        norm=cbor.f64be(norm),payload_cid=ids.cid(payload),payload_digest=ids.sha256(payload)))
    cut._participant_fences();cut._check_current();cut.budget.check()
    return dict(payload=payload,metadata=metadata,owner_state=state,state_digest=context['state_digest'],
        checkpoint_cid=report['checkpoint_cid'],training_cid=ids.cid(training),
        original_expiry_unix_ms=assignment['original_expiry_unix_ms'])


def certified(cut, *, block, layer, expert, sequence):
    """Original signed v3 row input; v4 selects the whole-share producer."""
    from mesh.runtime.committed_reads import CommittedReadCut
    require(type(cut) is CommittedReadCut and validate(cut._run) == CONTRIBUTION_POLICY,D.REFUSED_POLICY)
    _selection(dict(block=block,layer=layer,expert=expert,sequence=sequence,model=b'checked'),cut._run)
    return _certified_row(_certified_owner(cut,block=block,sequence=sequence),layer=layer,expert=expert)


def verify_packet(cut, signed, payload):
    """Independent input consumer, before ANY E/T2/T5/base authorization."""
    from mesh.runtime.committed_reads import CommittedReadCut
    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
    require(type(cut) is CommittedReadCut and type(signed) is bytes and
        0 < len(signed) <= S.CONTROL_BYTES and type(payload) is bytes and
        0 < len(payload) <= MAX_PAYLOAD,D.REFUSED_BINDING)
    member = cut.current_participant(cut.participant_id).value
    body = CONTRIBUTION.decode(envelope.verify('trunk-contribution',signed,member['node_pubkey']).body_bytes)
    require((body['participant_id'],body['incarnation']) ==
        (cut.participant_id,cut.incarnation),D.WRONG_INCARNATION)
    require(ids.cid(payload) == body['payload_cid'] and ids.sha256(payload) == body['payload_digest'],D.REFUSED_DIGEST)
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    artifact = FederatedHeadEvidence.from_bytes(payload)
    prepared = certified(cut,block=body['frag'],layer=artifact.manifest.key.layer_index,
        expert=artifact.manifest.key.expert_id,sequence=body['sequence'])
    require(body == prepared['metadata'] and payload == prepared['payload'],D.REFUSED_DIGEST,
        'signed native FHE differs from its complete original G/checkpoint/codec source')
    cut._participant_fences();cut._check_current();cut.budget.check()
    return prepared


def _reply(prepared, signed):
    return dict(signed=signed,payload_cid=ids.cid(prepared['payload']),size=len(prepared['payload']),
        checkpoint_cid=prepared['checkpoint_cid'],training_cid=prepared['training_cid'],
        state_digest=prepared['state_digest'],original_expiry_unix_ms=prepared['original_expiry_unix_ms'])


def _saved(saved):
    require(type(saved) is tuple and len(saved) == 4 and
        all(type(v) is bytes for v in saved[:3]) and 0 < len(saved[0]) <= S.CONTROL_BYTES+256 and
        0 < len(saved[1]) <= S.CONTROL_BYTES and 0 < len(saved[2]) <= MAX_PAYLOAD and
        type(saved[3]) is int and saved[3] > 0,D.PAYLOAD_FORK)
    try:reply = cbor.decode(saved[1])
    except (ValueError,TypeError,OverflowError):require(False,D.PAYLOAD_FORK)
    require(type(reply) is dict and set(reply) == {'signed','payload_cid','size','checkpoint_cid',
        'training_cid','state_digest','original_expiry_unix_ms'} and
        type(reply['signed']) is bytes and 0 < len(reply['signed']) <= S.CONTROL_BYTES and
        type(reply['size']) is int and reply['size'] == len(saved[2]) and
        all(ids.is_cid(reply[k]) for k in ('payload_cid','checkpoint_cid','training_cid')) and
        type(reply['state_digest']) is bytes and len(reply['state_digest']) == 32 and
        type(reply['original_expiry_unix_ms']) is int and reply['original_expiry_unix_ms'] == saved[3],D.PAYLOAD_FORK)
    return reply


def request(fleet, op, body, *, deadline, cancel):
    with V.unpacking_scope():
        return _request(fleet,op,body,deadline=deadline,cancel=cancel)


def _request(fleet, op, body, *, deadline, cancel):
    """Supervisor signing/read endpoint, retained bytes and ORIGINAL deadline."""
    run = fleet.learner.run_object
    require(op in (PREPARE,READ,PENDING) and validate(run) == CONTRIBUTION_POLICY,D.REFUSED_POLICY)
    _selection(body,run,reading=op == READ,pending=op == PENDING)
    budget = ReadBudget(deadline,cancel)
    budget.check();require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
    from mesh.runtime.fleet_native_grant_reads import read_grant_cut
    from mesh.runtime.fleet_native_window import reader_for,qualified_owner
    cut = read_grant_cut(fleet, budget, qualify=True)
    require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run),D.WRONG_RUN)
    require(qualified_owner(reader_for(fleet,cut)) is True,D.REFUSED_CAPACITY)
    own = cut.ownership(body['block']).value
    require(own['state'] == 'ACTIVE' and (own['holder_pid'],own['holder_inc']) ==
        (fleet.learner.pid,fleet.learner.inc) and cut.policy().value['run_status'] == 'TRAINING',D.REFUSED_TERM)
    key = tuple(body[k] for k in ('block','layer','expert','sequence'))
    def close(expiry):
        cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
        require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
        require(time.time_ns()//1_000_000 < expiry,D.REFUSED_DEADLINE)
    with budget.locked(fleet._lock),budget.locked(fleet.journal.lock):
        db = fleet.journal.db
        db.execute('CREATE TABLE IF NOT EXISTS trainer_native_contribution ('
            'block INTEGER,layer INTEGER,expert INTEGER,sequence INTEGER,request BLOB NOT NULL,'
            'reply BLOB NOT NULL,payload BLOB NOT NULL,expiry INTEGER NOT NULL,'
            'PRIMARY KEY(block,layer,expert,sequence))')
        saved = db.execute('SELECT request,reply,payload,expiry FROM trainer_native_contribution '
            'WHERE block=? AND layer=? AND expert=? AND sequence=?',key).fetchone()
        reply = None if saved is None else _saved(saved)
        if op in (READ,PENDING):
            if op == PENDING and saved is None:
                cut._participant_fences();cut._check_current();fleet.learner._check();budget.check()
                return dict(pending=[])
            require(saved is not None,D.RETRY_UNAVAILABLE)
            payload = saved[2]
            current = certified(cut,**{k:body[k] for k in ('block','layer','expert','sequence')})
            from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
            require(current['payload'] == payload and current['original_expiry_unix_ms'] == saved[3] and
                CONTRIBUTION.decode(envelope.verify('trunk-contribution',reply['signed'],
                    fleet.learner.identity.node_pubkey).body_bytes) == current['metadata'],D.PAYLOAD_FORK)
            require(reply == _reply(current,reply['signed']),D.PAYLOAD_FORK)
            close(saved[3])
            if op == PENDING:
                # A fresh QUERY budget can observe an already durable result.
                # It cannot refresh its original expiry, re-sign, recapture
                # device math, replace the original request or consume intake.
                return dict(pending=[reply])
            require(body['payload_cid'] == reply['payload_cid'] == ids.cid(payload) and
                body['offset'] < len(payload),D.REFUSED_DIGEST)
            answer = dict(cid=body['payload_cid'],offset=body['offset'],size=len(payload),
                raw=payload[body['offset']:body['offset']+PART_BYTES])
            close(saved[3]);return answer
        original = cbor.encode(dict(body,deadline=cbor.f64be(deadline)))
        require(saved is None or saved[0] == original,D.PAYLOAD_FORK,
            'native contribution retry changed original capture or deadline')
        prepared = certified(cut,**{k:body[k] for k in ('block','layer','expert','sequence')})
        from mesh.runtime.fleet_native_pages import state
        pages = fleet.state_pages
        actual = state(pages.assemble(body['model'],block=body['block'],deadline=deadline,cancel=cancel),
            cut._run,body['block'])
        require(actual.to_bytes() == prepared['owner_state'].to_bytes(),D.REFUSED_DIGEST,
            'physical owner differs from the original G-certified complete checkpoint')
        expiry = prepared['original_expiry_unix_ms']
        close(expiry)
        if saved is not None:
            from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
            require(saved[2] == prepared['payload'] and saved[3] == expiry and
                CONTRIBUTION.decode(envelope.verify('trunk-contribution',reply['signed'],
                    fleet.learner.identity.node_pubkey).body_bytes) == prepared['metadata'],D.PAYLOAD_FORK)
            require(reply == _reply(prepared,reply['signed']),D.PAYLOAD_FORK)
            close(expiry);return reply
        count,size = db.execute('SELECT COUNT(*),COALESCE(SUM(LENGTH(payload)),0) FROM trainer_native_contribution').fetchone()
        require(count < MAX_RETAINED and size+len(prepared['payload']) <= MAX_RETAINED_BYTES,D.REFUSED_LIMIT)
        close(expiry)
        signed = envelope.sign('trunk-contribution',prepared['metadata'],fleet.learner.identity.seed)
        require(envelope.verify('trunk-contribution',signed,fleet.learner.identity.node_pubkey).body ==
            prepared['metadata'],D.REFUSED_SIGNATURE)
        reply = _reply(prepared,signed)
        close(expiry)
        db.execute('INSERT INTO trainer_native_contribution VALUES (?,?,?,?,?,?,?,?)',
            (*key,original,cbor.encode(reply),prepared['payload'],expiry))
        close(expiry);return reply
