"""Prepare and verify the physical state and T2 inputs of a productive native FAA round."""
from mesh.control import schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.runtime import native_faa_pages as pages
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


PROPOSAL = S._contract('native-faa-round-proposal', (*S.context_fields(), S.FAA_NAME,
    S.F('version', S.UINT, choices=(1,)), S.F('parent_cid', S.CID), S.F('state_cid', S.CID),
    S.F('accepted_set_cid', S.CID), S.F('aggregation_cid', S.CID),
    S.F('requests', S.ARRAY, elem=S.F('request', S.BSTR, max_len=S.CONTROL_BYTES))))


def _validate_anchors(value):
    from mesh.runtime.native_faa_anchor_manifest import checked
    checked(value['anchors'], value['name'])


ANCHORED = S._contract(PROPOSAL.record, (*PROPOSAL.fields[1:],
    S.F('anchors', S.BSTR, max_len=S.CONTROL_BYTES)), version=2, check=_validate_anchors)


# Keep the original first-round wire shapes closed. Later rounds have their
# own wire versions and require the signed history policy.
def _later_schema(original, version, *, check=None):
    fields = [S.F('version', S.UINT, check=lambda n: require(1 < n < (1 << 64) - 1, D.REFUSED_BINDING))
              if field.name == 'version' else field for field in original.fields[1:]]
    return S._contract(PROPOSAL.record, fields, version=version, check=check)


REPEATED = _later_schema(PROPOSAL, 3)
REPEATED_ANCHORED = _later_schema(ANCHORED, 4, check=_validate_anchors)


def proposal_schema(run, version=1):
    from mesh.control.native_faa_paging import checkpoint_anchors, productive_version
    productive_version(run, version)
    if version > 1:
        return REPEATED_ANCHORED if checkpoint_anchors(run) else REPEATED
    return ANCHORED if checkpoint_anchors(run) else PROPOSAL


def build(kernel, measured, selected, factors, additions, reads, screen_keys, budget):
    """All live guards belong to the same elected read and remain in the issuing CAS."""
    run, name = kernel.r.ro, kernel.name
    from mesh.runtime.native_faa_round_assignment import next_version
    version = next_version(run, name, measured.parent)
    canonical = measured.canonical
    approved = set(canonical.packets)
    accepted = cbor.decode(canonical.accepted_entries)
    requests = {admission.raw: S.FAA_SUBMIT.encode(request) for _, _, request, admission, _ in selected}
    require(len(requests) == len(selected) and approved <= set(requests), D.REFUSED_RECEIPT)
    included = [requests[original] for original in canonical.packets]
    excluded = cbor.sorted_iarray([admission.accepted_entry() for _, _, _, admission, _ in selected
                                  if admission.raw not in approved], ('participant_id','incarnation','seq'))
    weights = []
    for admission, raw, weight in zip(canonical.packets, included, canonical.weights, strict=True):
        request = S.FAA_SUBMIT.decode(raw)
        ratios = [[f.numerator, f.denominator] for f in factors[admission]]
        weights.append(dict(participant_id=request['participant_id'], incarnation=request['incarnation'],
            sequence=request['seq'], packet_digest=request['packet_digest'], admission_digest=ids.sha256(admission),
            weight=weight, actual_tokens=request['actual_tokens'], staleness=ratios[0], probation=ratios[1],
            reputation=ratios[2]))
    def put(data):
        budget.check()
        return kernel.put(data)
    filtered = cbor.encode(sorted({ids.cid(raw) for raw in canonical.payloads}))
    history = cbor.encode([list(pair) for pair in additions])
    S.aggregation_replay_history(cbor.decode(history))
    guards = []
    for k in sorted(set(screen_keys)):
        require(reads.partition.key(k) in reads.rows, D.REFUSED_PREDECESSOR)
        row = reads.get(k)
        guards.append(dict(key=k, absent=True) if row is None else
                      dict(key=k, value=row.value, revision=row.mod_revision, lease=row.lease))
    guards = cbor.encode(guards)
    queue = reads.get('faa-pending/'+name)
    require(queue is not None and queue.value == measured.queue, D.REFUSED_PREDECESSOR)
    aggregation = S.FAA_AGGREGATION_SET.encode(dict(v=1, **S.binding_of(run), object_id=name, term=version+1, round_id=version,
        policy_cid=ids.cid(reads.get('policy').value), accepted_set_cid=put(filtered), accepted_set_digest=ids.sha256(filtered),
        entries=weights, decisions=cbor.decode(canonical.decisions), replay_history_cid=put(history),
        source_generation=version+1, source_revision=queue.mod_revision, dependencies=put(guards)))
    page_index = pages.stage(measured.state, run=run, name=name, version=version, put=put, boundary=budget.check)
    parent_cid, state_cid = put(measured.parent), ids.cid(measured.state)
    accepted_cid, aggregate_cid = put(canonical.accepted_entries), put(aggregation)
    schema = proposal_schema(run, version)
    extra = {}
    if schema in (ANCHORED, REPEATED_ANCHORED):
        from mesh.runtime.native_faa_anchor_manifest import build as anchors
        extra['anchors'] = anchors(run, name, measured.state, budget.check)
    proposal = schema.encode(dict(v=schema.version, **extra, **S.binding_of(run), name=name, version=version, parent_cid=parent_cid,
        state_cid=state_cid, accepted_set_cid=accepted_cid, aggregation_cid=aggregate_cid, requests=included))
    labels = {parent_cid:'faa-record', put(proposal):PROPOSAL.record, aggregate_cid:'faa-aggregation-set',
              ids.cid(guards):'aggregation-dependencies', ids.cid(history):'aggregation-list',
              ids.cid(filtered):'aggregation-list', page_index['cid']:pages.INDEX}
    dependencies = S.dependency_vector_bytes(cbor.sorted_iarray([dict(cid=cid,record=label)
                                             for cid,label in labels.items()], ('cid',)))
    record = dict(v=2, **S.binding_of(run), name=name, term=version+1, version=version, base=version-1, round=version,
        cohort_digest=ids.sha256(cbor.encode(dict(accepted=accepted, excluded=excluded))),
        proposal_cid=ids.cid(proposal), proposal_digest=ids.sha256(proposal), source_cid=parent_cid,
        dependencies=put(dependencies), state_cid=state_cid, state_digest=ids.sha256(measured.state),
        accepted_set_cid=accepted_cid, accepted_set_digest=ids.sha256(canonical.accepted_entries),
        accepted_count=len(accepted), settlement='canonical')
    excluded_raw = cbor.encode(excluded)
    outcome = {f.name:record[f.name] for f in S.FAA_OUTCOME_V2.fields if f.name in record}
    outcome.update(excluded_set_cid=put(excluded_raw), excluded_set_digest=ids.sha256(excluded_raw), excluded_count=len(excluded))
    budget.check()
    return dict(record=S.FAA_RECORD_V2.encode(record), outcome=S.FAA_OUTCOME_V2.encode(outcome),
                aggregation=aggregation, proposal=proposal, dependencies=dependencies)


def aggregate_root_bytes(name, version, aggregate):
    return S.RETENTION_ROOT.encode(dict(v=1, term=version, object=name, root_kind='aggregation',
        cid=ids.cid(aggregate), source_decision=ids.sha256(aggregate), pin_generation=version))


def verify_projected(rows, run, name, version=None):
    """Verify the installed T25 and each archive edge down to a requested productive round."""
    from mesh.control.native_faa_paging import productive_version
    live = 'faa/'+name
    require(name in S.FAA_NAMES and live in rows, D.REFUSED_RECEIPT)
    tip = productive_version(run, S.FAA_RECORD_V2.decode(rows[live])['version'])
    version = tip if version is None else productive_version(run, version)
    require(version <= tip and tip-version < len(rows), D.REFUSED_PREDECESSOR)
    for number in range(tip, version-1, -1):
        stage = _projected_round(rows, run, name, number, tip)
    return stage


def retained_record(rows, run, name, version):
    """Open a historical record through the exact successor that archived it."""
    require(type(version) is int and version >= 0, D.REFUSED_BINDING)
    verify_projected(rows, run, name, version+1)
    key = f'faa/{name}/{version}'
    require(key in rows, D.REFUSED_RECEIPT)
    record = S.FAA_RECORD_V2.decode(rows[key])
    require(record['version'] == version and record['name'] == name and
            S.binding_of(record) == S.binding_of(run), D.REFUSED_PREDECESSOR)
    return rows[key]


def _projected_round(rows, run, name, version, tip):
    from mesh.runtime import native_faa_round_staging as staging
    live = 'faa/'+name
    suffix = staging.key(name, version)
    state_root = 'root/'+live
    parent_key = f'{live}/{version-1}'
    prior_root = 'root/'+parent_key
    outcome_key = f'faa-outcome/{name}/{version}'
    aggregate_key = f'aggregation/{name}/{version}'
    sq = T.q_key('native-faa-round-stage', name, version)
    affected = (live, parent_key, state_root, prior_root, 'faa-pending/'+name, outcome_key,
                aggregate_key, 'root/aggregation/'+name)
    require(all(k in rows for k in (suffix, 'op/'+sq, *affected)), D.REFUSED_RECEIPT)
    stage = staging.STAGED.decode(rows[suffix])
    record = staging.accepted(run, stage, S.OPERATION_RECEIPT.decode(rows['op/'+sq]))
    q = T.q_key('faa', name, record['base'], record['cohort_digest'])
    require('op/'+q in rows, D.REFUSED_RECEIPT)
    settled = S.OPERATION_RECEIPT.decode(rows['op/'+q])
    aggregate = stage['aggregation']
    selected = live if version == tip else f'{live}/{version}'
    aggregate_root = 'root/aggregation/'+name
    if version < tip:
        aggregate_root += '/'+str(version)
    require(selected in rows and 'root/'+selected in rows and aggregate_root in rows, D.REFUSED_RECEIPT)
    current = S.RETENTION_ROOT.decode(rows['root/'+selected])
    previous = S.RETENTION_ROOT.decode(rows[prior_root])
    parent = S.validate_faa_parent(cbor.decode(rows[parent_key]), binding=S.binding_of(run),
                                  name=name, version=version, term=record['term'])
    require(parent.get('base') == (None if version == 1 else version-2) and
            parent['term'] == version and parent['settlement'] == 'canonical', D.REFUSED_PREDECESSOR)
    prior_q = T.q_key('faa', name, parent.get('base', 'none'), parent['cohort_digest'])
    require('op/'+prior_q in rows, D.REFUSED_RECEIPT)
    prior = S.OPERATION_RECEIPT.decode(rows['op/'+prior_q])
    for retained, operation, key, generation in ((previous,prior,prior_q,version), (current,settled,q,version+1)):
        require(S.binding_of(operation) == S.binding_of(run) and operation['q'] == key and
                operation['result'] == 'OK' and {state_root, live} <= set(operation['affected_keys']) and
                operation['decision_digest'] == T.payload_hash({k:operation[k] for k in
                    ('q','payload_hash','result','affected_keys')}) and retained['object'] == live and
                retained['root_kind'] == 'faa' and retained['term'] == retained['pin_generation'] == generation and
                retained['source_decision'] == operation['payload_hash'], D.REFUSED_RECEIPT)
    require(set(affected) <= set(settled['affected_keys']) and
        rows[aggregate_root] == aggregate_root_bytes(name, version, aggregate) and
        record['version'] == version and rows[selected] == stage['record'] and ids.cid(rows[parent_key]) == record['source_cid'] and
        rows[outcome_key] == stage['outcome'] and rows[aggregate_key] == aggregate,
        D.REFUSED_RECEIPT)
    if version > 1:
        archive = f'root/aggregation/{name}/{version-1}'
        require(archive in settled['affected_keys'] and archive in rows, D.REFUSED_RECEIPT)
        prior_aggregate = f'aggregation/{name}/{version-1}'
        require(prior_aggregate in rows, D.REFUSED_RECEIPT)
        require(rows[archive] == aggregate_root_bytes(name, version-1, rows[prior_aggregate]), D.REFUSED_RECEIPT)
    return stage


def document(label, value, rows, run):
    require(type(rows) is list, D.REFUSED_RECEIPT)
    services = {r['k']:r['row'] for r in rows if (r['domain'],r['partition']) == ('services','0')}
    raw = cbor.encode(value)
    if label == PROPOSAL.record:
        require(type(value) is dict, D.REFUSED_BINDING)
        proposal = proposal_schema(run, value.get('version')).validate(value)
        stage = verify_projected(services, run, proposal['name'], proposal['version'])
        require(stage['proposal'] == raw, D.REFUSED_DIGEST)
        return
    require(label == 'native-faa-round-cohort' and type(value) is list and value ==
            cbor.sorted_iarray(value, ('participant_id','incarnation','seq')), D.REFUSED_BINDING)
    for item in value:
        require(type(item) is dict and set(item) == {'participant_id','incarnation','seq','packet_digest'} and
                ids.is_hex64(item['participant_id']) and type(item['incarnation']) is int and item['incarnation'] > 0
                and type(item['seq']) is int and item['seq'] > 0 and type(item['packet_digest']) is bytes and
                len(item['packet_digest']) == 32, D.REFUSED_BINDING)
    from mesh.runtime.native_faa_round_staging import STAGED, key as stage_key
    cohort = (ids.cid(raw), ids.sha256(raw), len(value))
    for name in S.FAA_NAMES:
        if 'faa/'+name not in services:
            continue
        tip = S.FAA_RECORD_V2.decode(services['faa/'+name])['version']
        for key, raw_stage in services.items():
            if not key.startswith('native-faa-preparation/'+name+'/'):
                continue
            prepared = STAGED.decode(raw_stage)
            settled = S.FAA_OUTCOME_V2.decode(prepared['outcome'])
            version = settled['version']
            if 0 < version <= tip and key == stage_key(name, version) and any(
                    (settled[k+'_set_cid'],settled[k+'_set_digest'],settled[k+'_count']) == cohort
                    for k in ('accepted','excluded')):
                verify_projected(services, run, name, version)
                return
    require(False, D.REFUSED_RECEIPT)
