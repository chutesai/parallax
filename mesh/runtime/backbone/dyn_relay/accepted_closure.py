"""Blob dependencies exported from the ownership rows of a pinned snapshot.

Disk lookup supplies bytes only after a schema-owned source row cites the CID.
It cannot authorize DynBlob.Get; only an adopted head's dependency vector can.
"""
from mesh.control import schema as S
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def ownership_dependencies(combined, *, run_object, binding, read_blob, native_history=None, native_aggregation=None, control_seed=None, verify_v5_descriptor=None):
    """Return (dependency pairs, exact bytes) for committed frames/retained manifests.

    ``combined`` is export_snapshots' immutable cut, not a second live read.
    T-23 owns frame authentication and T-14 owns donor manifest authentication;
    their exact committed CIDs are preserved here. Receivers still verify the
    donor signature, full component bytes and every rank before installation.
    """
    S.snapshot_bytes(combined)
    run = S.RUN_OBJECTS.validate(run_object)
    if S.binding_of(run) != S.binding_of(binding):
        raise DynError(D.WRONG_RUN)
    labels, objects = {}, {}

    def add(cid, record, raw=None):
        if raw is None:
            # Another schema-owned source may already have supplied these
            # exact CID-checked bytes in this export (including inline
            # preparation metadata). This is immutable data, not authority.
            raw = objects.get(cid)
        if raw is None:
            raw = read_blob(cid)
        if raw is None:
            raise DynError(D.RETRY_UNAVAILABLE, f'committed {record} bytes unavailable')
        if type(raw) is not bytes or ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, f'committed {record} CID differs')
        if len(raw) > S.BULK_BYTES:
            raise DynError(D.REFUSED_LIMIT, f'{record} requires approved paging')
        # The empty packet/replay list is the SAME canonical bytes as E's
        # empty consumed vector. Keep its existing owning codec label; every
        # citing aggregation field still checks its own digest and semantics.
        if record == 'aggregation-list' and raw == cbor.encode([]):
            record = 'consumed-vector'
        if cid in labels and labels[cid] != record:
            raise DynError(D.REFUSED_BINDING, 'ownership dependency labels conflict')
        labels[cid], objects[cid] = record, raw
        return raw

    def read_with_exported_pages(cid):
        # The aggregation row, E frame and donor point can name the same
        # physical chunk. Each descriptor verifies the complete page again
        # against its own state. Use this export's already checked bytes.
        if labels.get(cid) == 'block-state-page':
            return objects[cid]
        return read_blob(cid)

    # Both the aggregation element and every citing E frame require this
    # closure. The exact row bytes determine its immutable dependencies in
    # this export. Each frame still checks its own ordered stream vector.
    streams_by_aggregation = {}

    def aggregation_dependencies(row):
        from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
        from mesh.runtime.fleet_cpu_contribution import PAYLOAD
        from mesh.runtime import fleet_state_pages as pages
        if row['row'] in streams_by_aggregation:
            return streams_by_aggregation[row['row']]
        aggregation = S.AGGREGATION_SET.decode(row['row'])
        add(ids.cid(row['row']),'aggregation-set',row['row'])
        accepted_raw = add(aggregation['accepted_set_cid'], 'aggregation-list',
            S.aggregation_accepted_bytes(aggregation['entries']))
        if ids.sha256(accepted_raw) != aggregation['accepted_set_digest']:
            raise DynError(D.REFUSED_DIGEST,'accepted CPU packet set digest differs')
        accepted = cbor.decode(accepted_raw)
        add(aggregation['replay_history_cid'], 'aggregation-list', aggregation.get('inline_replay_history'))
        add(aggregation['dependencies'],'aggregation-dependencies',aggregation.get('inline_dependencies'))
        streams = []
        for packet_cid in accepted:
            signed = add(packet_cid,'trunk-contribution')
            packet = CONTRIBUTION.decode(envelope.open_envelope(signed)['body'])
            streams.append(dict(stream_id=packet['participant_id'],seq=packet['sequence']))
            original = add(packet['payload_cid'],'cpu-trained-contribution')
            if ids.sha256(original) != packet['payload_digest']:
                raise DynError(D.REFUSED_DIGEST,'CPU contribution payload differs')
            value = PAYLOAD.decode(original)
            descriptor = pages.describe(value['model'],run_object=run,block=0,term=1,fold_seq=2)
            if descriptor is None:
                raise DynError(D.REFUSED_BINDING,'CPU contribution pages unavailable')
            _, originals = pages.read(descriptor,read_with_exported_pages,run_object=run)
            for page_cid,page in originals.items():add(page_cid,'block-state-page',page)
        streams_by_aggregation[row['row']] = streams
        return streams

    if run.get('native_trunk_model', {}).get('v') in (3, 4, 5):
        from mesh.runtime.native_trunk_retention import dependencies as trunk_dependencies
        trunk_dependencies(combined, run, read_blob, add)
    if 'cpu_lifecycle' in run:
        from mesh.runtime.cpu_trunk_seed import export_dependencies
        export_dependencies(combined, run_object=run, read_blob=read_blob, add=add)
        from mesh.runtime.cpu_faa_seeds import export_dependencies as faa_dependencies
        faa_dependencies(combined, run_object=run, add=add)
    if run.get('native_initialization', {}).get('v') == 3:
        from mesh.runtime import native_first_history as history, native_trained_history as trained
        from mesh.runtime.native_first_proof import PUBLICATION_TIME
        for element in combined:
            if element['domain'] == 'ownership' and element['k'].startswith(('native-first-publication-time/', 'native-trained-publication-time/')):
                stamp = PUBLICATION_TIME.decode(element['row'])
                if stamp['v'] == 1:continue
                cid = stamp['witness_cid']
                second = element['k'].startswith('native-trained-')
                if native_history is None:
                    raw = read_blob(cid)
                elif second:
                    raw = native_history(stamp['block'], cid, trained=True)
                else:
                    raw = native_history(stamp['block'], cid)
                if type(raw) is not bytes or ids.cid(raw) != cid:
                    raise DynError(D.REFUSED_DIGEST, 'original native first publication witness unavailable')
                history.validate_closure(cbor.decode(raw), run, combined, trained=second)
                add(cid, trained.RECORD_NAME if second else history.RECORD, raw)
    if 'native_member_history' in run:
        from mesh.control.native_owner_seal import SEAL
        from mesh.runtime.native_qualification_closure import vector_objects
        for element in combined:
            if element['domain'] == 'members' and element['k'].startswith('native-member-seal/'):
                vector_objects(SEAL.decode(element['row'])['dependencies'], run, add)
    from mesh.control.native_training_source import export_dependencies as native_training_dependencies
    native_training_dependencies(combined,run=run,add=add)
    from mesh.control.native_checkpoint_metadata import RECORD, required_parts
    for cid, raw in required_parts(combined, run, read_blob).items():
        add(cid, RECORD, raw)
    from mesh.runtime.native_faa_pending import export as native_faa_pending
    native_faa_pending(combined, run=run, add=add)
    from mesh.runtime.native_faa_work_pages import export as native_faa_work
    native_faa_work(combined, run=run, add=add, read=read_blob)
    from mesh.runtime.fleet_native_original_assignment import export_dependencies as native_roster_dependencies
    native_roster_dependencies(combined,run=run,add=add)
    current_policy_cid = next(
        (ids.cid(e['row']) for e in combined if (e['domain'], e['partition'], e['k']) == ('services', '0', 'policy')),
        None,
    )
    for row in combined:
        if (run.get('execution_profile') == 'production' and
                row['domain'] == 'members' and row['k'].startswith('owner-evidence/')):
            from mesh.runtime.native_qualification_closure import dependencies
            for cid, (name, raw) in dependencies(row, run, read_blob, current_policy_cid=current_policy_cid).items():
                add(cid, name, raw)
        if row['domain'] == 'services' and row['k'].startswith('readiness/'):
            # Preserve the original signed T-46 proof for current TRAINING
            # consumers; a row selector is not substitute envelope bytes.
            proof = S.READINESS_PROOF.decode(envelope.open_envelope(row['row'])['body'])
            if S.binding_of(proof) != S.binding_of(binding) or row['k'] != 'readiness/' + ids.cid(row['row']).hex():
                raise DynError(D.REFUSED_BINDING, 'readiness proof source differs')
            add(ids.cid(row['row']), 'readiness-proof', row['row'])
        if row['k'] == 'cpu-handoff-input/0':
            source = S.CPU_HANDOFF_INPUT.decode(row['row'])
            from mesh.control.services.cpu_work_batch import dependency_vector
            raw = read_blob(source['dependencies'])
            if raw is None:
                raw = dependency_vector(source, schema=S.CPU_HANDOFF_INPUT)
            vector = add(source['dependencies'], 'source-dependency-vector', raw)
            deps=cbor.decode(vector)
            S.dependency_vector_bytes(deps)
            for dep in deps:add(dep['cid'],dep['record'])
        if row['domain'] == 'ownership' and row['k'] == 'safe-point/0':
            from mesh.runtime import cpu_handoff as I, fleet_state_pages as pages
            from mesh.control.services.planner import OWN
            owns=[e['row'] for e in combined if (e['domain'],e['partition'],e['k']) == ('ownership',row['partition'],'own/0')]
            heads=[e['row'] for e in combined if (e['domain'],e['partition'],e['k']) == ('ownership',row['partition'],'head/0')]
            if len(owns) != 1 or len(heads) != 1:raise DynError(D.REFUSED_RECEIPT)
            # The historical donor point pins a prior ACTIVE term. Retained
            # exact bytes stay useful after Activate without granting effects.
            point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(row['row'])['body'])
            original=dict(OWN.decode(owns[0]),state='ACTIVE',term=point['own_term'],
                holder_pid=point['participant_id'],holder_inc=1)
            point,state,closure=I.verify(row['row'],run=run,own=original,head_raw=heads[0],fetch=read_with_exported_pages)
            add(ids.cid(row['row']),'cpu-handoff-safe-point',row['row'])
            add(ids.cid(point['manifest']),'handoff-manifest',point['manifest'])
            for cid,data in closure.items():add(cid,'block-state-page',data)
        if row['domain'] == 'ownership' and row['k'] == 'capacity-copy':
            from mesh.control.projection import SOURCE_COPY
            source=SOURCE_COPY.decode(row['row'])
            capacity = read_blob(source['payload_cid'])
            if capacity is None:
                # T58 writes the preimage on its own relay. Its original
                # signed snapshot commits both counters used to produce it.
                handoff = next((entry for entry in combined if
                    (entry['domain'], entry['partition'], entry['k']) ==
                    ('ownership', row['partition'], 'cpu-handoff-input/0')), None)
                if handoff is not None:
                    from mesh.control.services.cpu_handoff_source import exported_capacity
                    original = S.CPU_HANDOFF_INPUT.decode(handoff['row'])
                    snapshot = add(original['snapshot_cid'], 'snapshot')
                    capacity = exported_capacity(source, original, snapshot)
            add(source['payload_cid'], 'handoff-capacity', capacity)
        if row['k'].startswith('cpu-work-batch/') or row['k'] == 'cpu-screen-cut':
            screen = row['k'] == 'cpu-screen-cut'
            source = (S.CPU_SCREEN_CUT if screen else S.CPU_WORK_BATCH).decode(row['row'])
            if S.binding_of(source) != S.binding_of(binding) or not screen and row['k'] != S.rest(
                    'cpu-work-batch',source['participant_id'],source['incarnation']):
                raise DynError(D.REFUSED_BINDING,'CPU work batch source differs')
            # Productive FAA metadata cites the exact complete assignment
            # batch, as well as every original grant and Complete receipt.
            # Export that owning row's bytes under its existing schema label.
            originals = {}
            if not screen:
                from mesh.control.services.cpu_work_batch import dependency_vector
                add(ids.cid(row['row']),'cpu-work-batch',row['row'])
                # The projector and head publisher may be different relays.
                # These canonical vector bytes come from the committed
                # batch's EXACT typed CIDs, never a new source observation.
                vector = add(source['dependencies'],'source-dependency-vector',dependency_vector(source))
                snapshot = cbor.decode(add(source['snapshot_cid'],'snapshot'))
                S.snapshot_bytes(snapshot)
                originals = {ids.cid(e['row']):e['row'] for e in snapshot
                    if (e['domain'],e['partition']) == ('grants','0')}
                # G retained the exact issued response inside each original
                # work result. Its bytes need not exist as a separate local
                # blob on this publisher. Receivers still verify the signed
                # head, source proof, all ordered results/receipts and grants.
                for cid in source['work_cids']:
                    raw = originals.get(cid)
                    if raw is not None:
                        grant = S.CPU_WORK_RESULT.decode(raw)['grant_bytes']
                        originals[ids.cid(grant)] = grant
            else:
                from mesh.control.services.cpu_work_batch import dependency_vector
                vector = add(source['dependencies'],'source-dependency-vector',
                    dependency_vector(source,schema=S.CPU_SCREEN_CUT))
            deps = cbor.decode(vector)
            S.dependency_vector_bytes(deps)
            for dep in deps:
                add(dep['cid'],dep['record'],originals.get(dep['cid']))
        if row['k'].startswith('relay-copy/'):
            from mesh.control.projection import SOURCE_COPY
            from mesh.control.services.placement import source_copy_digest
            copy = SOURCE_COPY.decode(row['row'])
            peer = bytes.fromhex(row['k'].split('/')[1])
            originals = [e['row'] for e in combined if e['domain'] == 'relays'
                and e['partition'] == '0' and e['k'] == 'relay/'+peer.hex()]
            if (len(originals) != 1 or copy['copy_kind'] != 'relay'
                    or copy['decision_digest'] != source_copy_digest(copy)
                    or ids.cid(originals[0]) != copy['payload_cid']
                    or ids.sha256(originals[0]) != copy['payload_digest']):
                raise DynError(D.REFUSED_RECEIPT, 'relay copy differs from exact committed source'
                    + f" ({row['domain']}/{row['partition']}/relay-copy/{peer.hex()[:16]}"
                    + f" originals={len(originals)} copy_revision={copy.get('source_revision')})")
            add(copy['payload_cid'], 'relay', originals[0])
        if row['k'].startswith('relay-eligibility/'):
            source = S.RELAY_ELIGIBILITY_SOURCE.decode(row['row'])
            if source['binding'] != S.binding_of(binding) or row['k'] != 'relay-eligibility/'+source['peer_id'].hex():
                raise DynError(D.REFUSED_BINDING, 'relay eligibility source identity differs')
            add(ids.cid(row['row']), 'relay-eligibility-source', row['row'])
            vector = add(source['dependencies'], 'source-dependency-vector')
            deps = cbor.decode(vector)
            S.dependency_vector_bytes(deps)
            for dep in deps:
                add(dep['cid'], dep['record'])
        if row['domain'] != 'ownership':
            continue
        prefix, _, suffix = row['k'].partition('/')
        if prefix == 'ready':
            from mesh.discovery.source_schemas import decode_ready_source
            ready = decode_ready_source(row['row'],run,combined)
            if row['k'] != S.rest('ready',ready['block'],ready['attempt_id']):
                raise DynError(D.REFUSED_BINDING,'READY source path differs')
            add(ids.cid(row['row']),'ready-record',row['row'])
        if prefix == 'aggregation' and run.get('native_initialization', {}).get('v') == 3:
            # E has already written this exact aggregate into its quorum row.
            # A later head publisher or elected verifier must be able to read
            # the predecessor even if another relay served that first E.
            aggregate = S.AGGREGATION_SET.decode(row['row'])
            if (S.binding_of(aggregate) != S.binding_of(run) or
                    row['k'] != S.rest('aggregation', aggregate['object_id'], aggregate['round_id'])):
                raise DynError(D.REFUSED_BINDING, 'native aggregate source identity differs')
            add(ids.cid(row['row']), 'aggregation-set', row['row'])
            from mesh.runtime.fleet_native_opening_numerical import enabled
            if enabled(run):
                keys = ('dependencies', 'accepted_set_cid', 'replay_history_cid')
                original = (native_aggregation(row['partition'], aggregate) if native_aggregation is not None
                            else [None] * len(keys))
                for key, label, blob in zip(keys, ('aggregation-dependencies', 'aggregation-list', 'aggregation-list'),
                                            original, strict=True):
                    add(aggregate[key], label, blob)
        if prefix == 'aggregation' and 'cpu_ownership' in run:
            aggregation_dependencies(row)
        from mesh.runtime.native_trained_history import retained_parent
        if prefix == 'head' or retained_parent(row, run, combined):
            from mesh.runtime.promotion_adoption import HEAD_RECORD
            head = HEAD_RECORD.decode(row['row'])
            if prefix == 'head' and suffix != str(head['block']):
                raise DynError(D.REFUSED_BINDING, 'head source path differs from block')
            add(ids.cid(row['row']), 'head-record', row['row'])
            vector = cbor.encode(head['consumed_vector'])
            add(head['consumed_vector_cid'], 'consumed-vector', vector)
            for cid in head['frame_cids']:
                frame = add(cid, 'evl-frame')
                if 'cpu_ownership' in run and head['fold_seq'] == 2:
                    from mesh.runtime.backbone.dyn_handlers import publication as E
                    from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
                    from mesh.runtime.fleet_cpu_contribution import PAYLOAD
                    from mesh.runtime import fleet_state_pages as pages
                    import struct
                    size = struct.unpack('>I',frame[:4])[0]
                    payload = E._payload(frame[4+size:])
                    aggregation_rows = [e for e in combined if (e['domain'],e['partition'],e['k']) ==
                        ('ownership',row['partition'],'aggregation/0/2')]
                    if len(aggregation_rows) != 1:
                        raise DynError(D.REFUSED_RECEIPT,'trained E head lacks its original accepted-set record')
                    streams = aggregation_dependencies(aggregation_rows[0])
                    if cbor.sorted_iarray(streams,('stream_id','seq')) != payload['contribution_ids']:
                        raise DynError(D.REFUSED_BINDING,'CPU accepted packets differ from E intake')
                if 'state_paging' not in run:
                    continue
                from mesh.runtime.backbone.dyn_handlers import publication as E
                from mesh.runtime import fleet_state_pages as pages
                import struct
                size = struct.unpack('>I', frame[:4])[0]
                descriptor = pages.describe(E._payload(frame[4+size:])['model'], run_object=run,
                    block=head['block'], term=head['term'], fold_seq=head['fold_seq'])
                if descriptor is not None:
                    if descriptor['v'] == 5 and verify_v5_descriptor is not None:
                        index_roots = verify_v5_descriptor(descriptor)
                        if index_roots is not None:
                            for page_cid in descriptor['page_cids']:
                                add(page_cid, 'block-state-page', index_roots[page_cid])
                            continue
                    _, closure = pages.read(descriptor, read_with_exported_pages, run_object=run)
                    if descriptor['v'] == 5:
                        # Retain every actual durable page but put only the
                        # bounded index roots in the control vector. Native
                        # Get validates the exact accepted E/index edge.
                        objects.update(closure)
                        closure = {cid:closure[cid] for cid in descriptor['page_cids']}
                    for page_cid, page in closure.items():
                        add(page_cid, 'block-state-page', page)
        elif prefix == 'own':
            from mesh.runtime.owner_assignment import OWN_ROW
            own = OWN_ROW.decode(row['row'])
            if suffix != str(own['block']):
                raise DynError(D.REFUSED_BINDING, 'ownership source path differs from block')
            cid = own.get('retained_manifest_cid')
            if cid is None:
                continue
            # Only T-14/T-16 retained ownership, never Ack/staging or an OPEN
            # offer, exports a handoff manifest. Old retained cuts remain usable
            # for restart; HandoffAttempt binds the current exact target/cut.
            raw = add(cid, 'handoff-manifest')
            body = S.ownership_schema('handoff-manifest', run).decode(envelope.open_envelope(raw)['body'])
            if S.binding_of(body) != S.binding_of(binding) or body['block'] != own['block']:
                raise DynError(D.REFUSED_BINDING, 'retained manifest source differs')
            if 'cpu_ownership' in run:
                points=[e['row'] for e in combined if (e['domain'],e['partition'],e['k']) ==
                    ('ownership',row['partition'],'safe-point/0')]
                if len(points) != 1:raise DynError(D.REFUSED_RECEIPT,'CPU retained manifest lacks signed full pages')
                from mesh.runtime import cpu_handoff as I
                point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(points[0])['body'])
                if point['manifest'] != raw:raise DynError(D.REFUSED_DIGEST,'retained manifest differs from exact donor')
                # The signed safe-point page closure above reconstructs all
                # twelve ORIGINAL component CIDs, including >1 MiB components.
                continue
            if body['v'] == 3:
                from mesh.runtime.fleet_native_manifest import load
                from mesh.runtime.owner_assignment import BlockGeometry
                g = run['geometry']
                geometry = BlockGeometry(tuple((n%g['B'],l,e) for n,(l,e) in enumerate(
                    (l,e) for l in range(g['layers']) for e in range(g['experts']))),1,2)
                _,closure = load(body,read_blob,run_object=run,geometry=geometry)
                objects.update(closure)
                doc = S.BLOCK_STATE_PAGES_V5.decode(body['state_model'])
                for cid in doc['page_cids']:add(cid,'block-state-page',closure[cid])
                continue
            for component in body['components']:
                data = add(component['cid'], 'handoff-component')
                if len(data) != component['byte_len']:
                    raise DynError(D.REFUSED_DIGEST, 'retained component length differs')
    if S.is_native_owner_layout(run):
        from mesh.runtime import faa_retention as retention
        retention.export(combined, run=run, add=add, labels=labels, read_page=read_blob, control_seed=control_seed)
    return tuple(sorted(labels.items())), objects
