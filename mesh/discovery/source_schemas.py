"""Owning-schema bindings for the combined B3.12 source cut.

Export selectors are inventory, not validators. Each supported key below has
an explicit domain, schema and identity. Unknown variants fail closed. These
checks establish row structure/context; head acceptance still establishes that
the source was committed and accepted.
"""
from functools import lru_cache
import re

from mesh.control import schema as S, txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, detail):
    if not ok:
        raise DynError(D.RECORD_REJECTED, detail)


def decode_ready_source(raw,run_object,source_rows):
    """Original signed READY body, using its accepted member's stable key.

    Retained rows can outlive an incarnation. This authenticates historical
    bytes only; current owner/incarnation, receipts and admission remain the
    effect/installation consumer's responsibility.
    """
    from mesh.control import members as M
    require(run_object is not None and run_object['v'] == 2 and type(source_rows) is list,
        'signed READY needs its complete accepted source')
    body = S.ownership_schema('ready',run_object).decode(envelope.open_envelope(raw)['body'])
    members = [M.PARTICIPANT_RECORD.decode(e['row']) for e in source_rows if
        (e['domain'],e['partition'],e['k']) == ('members','0','part/'+body['participant_id'])]
    require(len(members) == 1 and members[0]['participant_id'] == body['participant_id']
        == body['target_pid'] == ids.participant_id(members[0]['node_pubkey']),
        'READY original member/key identity differs')
    value = S.ownership_schema('ready',run_object).decode(envelope.verify(
        'ready',raw,members[0]['node_pubkey']).body_bytes)
    require(S.binding_of(value) == S.binding_of(run_object),'READY original run differs')
    return value


def _validate_imported_revoke_ack(raw, key, partition, run, routes):
    from mesh.control.members import PROJECTION_ACK
    ack = PROJECTION_ACK.decode(raw)
    domain, _, target = ack['destination'].partition('/')
    require(partition == '0' and domain in ('grants', 'ownership', 'placement', 'services')
        and S._COMPONENT.fullmatch(target) and key == S.rest('revoke-ack', ack['revoke_id'], domain+'_'+target),
        'members revoke acknowledgement selector differs')
    if 'cluster_geneses_cid' in run:
        require(any((row['domain'], row['partition']) == (domain, target) for row in routes),
            'revoke acknowledgement destination is outside run')
    else:
        require(target == '0', 'revoke acknowledgement destination is outside singleton run')
    require(S.binding_of(ack) == S.binding_of(run) and ack['auth_deleted']
        and ack.get('destination_revision', 0) > 0, 'members revoke acknowledgement lacks committed deletion')
    if domain == 'grants':
        require(ack.get('abandon_complete') is True and ack.get('outstanding') == 0
            and 'abandon_receipt_digest' in ack, 'grants revoke acknowledgement lacks settlement')
    require(ack['decision_digest'] == T.payload_hash({k: ack[k] for k in
        ('revoke_id', 'affected_keys', 'fence_digest')}), 'revoke acknowledgement decision differs')


def _text(value):
    return value.hex() if type(value) is bytes else str(value)


@lru_cache(maxsize=1)
def bindings():
    from mesh.runtime import native_faa_assignment, native_faa_round_staging
    from mesh.control import members as M
    from mesh.data import grants as G
    from mesh.control.services.native_execution import BUDGET as NATIVE_GRANT_BUDGET
    from mesh.discovery import records as R
    from mesh.control.services import reputation, shard_clock, verifier
    from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
    from mesh.control.relays import RELAY_FENCE
    from mesh.control.liveness import LIVENESS_DELTA, RELAY_LEASE

    # (domains, exact key template, owner schema, minimum RunObject version).
    # Braced components must equal the typed field, never merely match a prefix.
    rows = [
        ('ownership', 'own/{block}', R.OWN, 1),
        ('placement', 'home/{frag}', R.HOME, 1),
        ('placement', 'trunk-parent/{frag}', S.TRUNK_PARENT_V2, 2),
        ('placement', 'cpu-trunk-seed/{frag}', S.CPU_TRUNK_SEED_V2, 2),
        ('placement', 'native-trunk-seed/{frag}', S.NATIVE_TRUNK_SEED, 2),
        ('placement', 'tile/{cid}', R.TILE, 1),
        ('placement', 'mbox/{owner_pid}', R.MBOX, 1),
        (S.DOMAINS, 'fence/{participant_id}/{incarnation}', M.FENCE_RECORD, 1),
        ('members', 'pterm/{participant_id}', M.PARTICIPANT_TERM, 1),
        ('relays', 'relay/{relay_id}', S.RELAY_RECORD, 1),
        ('relays', 'fence/relay/{peer_id}', RELAY_FENCE, 1),
        (S.DOMAINS, 'relay-auth/{peer_id}', RELAY_AUTH, 2),
        (S.DOMAINS, 'relay-sess/{peer_id}', RELAY_SESSION, 2),
        ('members', 'part/{participant_id}', M.PARTICIPANT_RECORD, 1),
        ('members', 'sess/{participant_id}', M.SESSION_RECORD, 1),
        ('members', 'liveness-delta/{relay_peer_id}/{slot}', LIVENESS_DELTA, 2),
        ('members', 'liveness-relay/{peer_id}', RELAY_LEASE, 2),
        (S.DOMAINS, 'src/member/{participant_id}', M.SOURCE_MEMBER, 2),
        ('members', 'auth/{participant_id}/{incarnation}', M.AUTH_KEY, 1),
        (('members', 'ownership'), 'owner-evidence/{participant_id}', S.OWNER_CAPABILITY_SOURCE, 1),
        ('ownership', 'owner-eligibility/{participant_id}', M.OWNER_ELIGIBILITY, 1),
        ('grants', 'corpus', G.CORPUS, 1),
        ('grants', 'counters', G.COUNTERS, 1),
        ('grants', 'abandon-complete/{revoke_id}', G.ABANDON_COMPLETE, 2),
        ('grants', 'range/{range_id}', G.RANGE, 1),
        ('grants', 'grant-index/{participant_id}', G.INDEX, 1),
        ('grants', 'grant-index/{participant_id}/{incarnation}', G.INDEX, 1),
        ('grants', 'part/{range_id}/{part}', G.PART, 1),
        ('grants', 'completion-index/{range_id}/{part}', G.COMPLETION, 1),
        ('grants', 'grant/{participant_id}/{incarnation}/{request_seq}', G.RECEIPT, 1),
        ('grants', 'op/{q}', S.OPERATION_RECEIPT, 1),
        ('grants', 'replay/index/{scope}', S.REPLAY_INDEX, 1),
        ('services', 'op/{q}', S.OPERATION_RECEIPT, 2),
        ('ownership', 'op/{q}', S.OPERATION_RECEIPT, 2),
        ('placement', 'op/{q}', S.OPERATION_RECEIPT, 2),
        ('services', 'replay/index/{scope}', S.REPLAY_INDEX, 2),
        ('members', 'admission-queue/state', S.ADMISSION_QUEUE_STATE, 2),
        ('members', 'admission-queue/terminal/{ticket}', S.ADMISSION_TERMINAL, 1),
        ('members', 'admission-ledger/{node_pubkey_digest}', S.ADMISSION_LEDGER, 1),
        ('members', 'admission-revoked/{credential_id}', S.ADMISSION_LEDGER, 1),
        ('members', 'admission-alarm/{alarm_id}', S.ADMISSION_ALARM, 1),
        ('services', 'admission-decision/{participant_id}/{incarnation}', S.ADMISSION_DECISION, 1),
        ('services', 'productive-work/{participant_id}/{incarnation}/{seq}', S.PRODUCTIVE_WORK_EVIDENCE, 1),
        ('services', 'productive-work/{work_id}', S.PRODUCTIVE_WORK_EVIDENCE_V2, 2),
        ('grants', 'productive-work/{work_id}', S.PRODUCTIVE_WORK_EVIDENCE_V2, 2),
        (S.DOMAINS, 'relay-eligibility/{peer_id}', S.RELAY_ELIGIBILITY_SOURCE, 2),
        (('ownership', 'services'), 'aggregation-decision/{object_id}/{round_id}', S.AGGREGATION_DECISION_SOURCE, 2),
        (('ownership', 'services'), 'async-source/{packet_digest}', S.ASYNC_SOURCE, 2),
        (('members', 'grants'), 'proven-window/{participant_id}/{incarnation}', S.PROVEN_G_WINDOW, 2),
        (('members', 'grants'), 'proven-window/{participant_id}/{incarnation}/{window_sequence}', S.PROVEN_G_WINDOW, 2),
        ('grants', 'issue/{range_id}', S.ISSUED_RANGE_SOURCE, 2),
        ('grants', 'terminal-work/{work_id}', S.TERMINAL_WORK, 2),
        ('grants', 'cpu-budget/{participant_id}/{incarnation}', S.CPU_EXECUTION_BUDGET, 2),
        ('grants', 'native-budget/{participant_id}/{incarnation}', NATIVE_GRANT_BUDGET, 2),
        ('grants', 'cpu-work/{range_id}', S.CPU_WORK_RESULT, 2),
        ('grants', 'cpu-work-observation/{range_id}', S.CPU_WORK_OBSERVATION, 2),
        ('grants', 'cpu-progress/{participant_id}/{incarnation}', S.CPU_WORK_PROGRESS, 2),
        ('ownership', 'cpu-owner-bootstrap', S.CPU_OWNER_BOOTSTRAP, 2),
        ('ownership', 'native-initial-parent/{block}', S.NATIVE_INITIAL_PARENT, 2),
        ('ownership', 'native-initial-origin', S.NATIVE_INITIAL_ORIGIN, 2),
        ('ownership', 'native-owner-bootstrap/{block}', S.NATIVE_OWNER_BOOTSTRAP, 2),
        ('ownership', 'native-initial-group/{group}', S.NATIVE_INITIAL_GROUP, 2),
        ('ownership', 'native-ready-group/{group}', S.NATIVE_READY_GROUP, 2),
        ('ownership','cpu-handoff-input/0',S.CPU_HANDOFF_INPUT,2),
        ('members','capacity-counter/{participant_id}',M.CAPACITY_COUNTER,2),
        ('members','capacity-reservation/{participant_id}/{reservation_id}',M.CAPACITY_RESERVATION,2),
        ('members','op/{q}',S.OPERATION_RECEIPT,2),
        (('ownership', 'services'), 'cpu-work-batch/{participant_id}/{incarnation}', S.CPU_WORK_BATCH, 2),
        (('ownership','services'), 'cpu-screen-cut', S.CPU_SCREEN_CUT, 2),
        ('ownership', 'aggregation/{object_id}/{round_id}', S.AGGREGATION_SET, 2),
        ('services', 'aggregation/{object_id}/{round_id}', S.FAA_AGGREGATION_SET, 2),
        (('ownership','services'), 'root/aggregation/{object}', S.RETENTION_ROOT, 2),
        ('grants', 'shard-clock/aggregate', shard_clock.AGGREGATE, 2),
        ('grants', 'shard-clock/pending', shard_clock.PENDING, 2),
        ('services', 'opening-source', S.OPENING_SOURCE, 2),
        ('ownership', 'assignment/{block}/{own_term}', S.OPENING_ASSIGNMENT, 2),
        ('ownership', 'proof-assignment/{object_id}', S.ASSIGNMENT_EVIDENCE, 2),
        ('services', 'reputation/{participant_id}/{incarnation}', reputation.REPUTATION_RECORD, 2),
        ('services', 'faa/{name}', S.FAA_RECORD_V2, 2),
        ('services', 'faa/{name}/{version}', S.FAA_RECORD_V2, 2),
        ('services', 'faa-pending/{name}', S.FAA_PENDING_V2, 2),
        ('services', 'native-faa-preparation/{name}/1', native_faa_round_staging.STAGED, 2),
        ('services', 'native-faa-origin/{name}', native_faa_assignment.ORIGIN, 2),
        ('services', 'native-faa-assignment/{object_id}/1', S.ASSIGNMENT_EVIDENCE, 2),
        ('services', 'native-faa-assignment-source/{object_id}/1', S.ASSIGNMENT_CUT, 2),
        ('services', 'native-faa-assignment/{object_id}', S.ASSIGNMENT_EVIDENCE, 2),
        ('services', 'native-faa-assignment-source/{object_id}', S.ASSIGNMENT_CUT, 2),
        ('services', 'faa-seed/{name}', S.FAA_INITIAL_PARENT, 2),
        ('services', 'faa-outcome/{name}/{version}', S.FAA_OUTCOME_V2, 2),
        ('services', 'faa-admit/{name}/{contributor_pid}/{contributor_inc}/{seq}', S.FAA_ADMISSION_V2, 2),
        ('grants', 'verification/accounting', S.VERIFICATION_ACCOUNTING, 2),
        ('grants', 'verification/grant/{duplicate_range_id}', S.VERIFICATION_WORK_ASSIGNMENT, 2),
        ('services', 'verification/accounting', S.VERIFICATION_ACCOUNTING, 2),
        ('services', 'verification/seed', verifier.SELECTION_STATE, 2),
        ('services', 'verification/grant/{duplicate_grant_id}', verifier.GRANT_ASSIGNMENT, 2),
        ('services', 'verification/ejection/{participant_id}/{incarnation}', verifier.EJECTION, 2),
        ('services', 'verification/slot/{participant_id}/{incarnation}/{slot}', verifier.SLOT, 2),
        ('services', 'verification/fork/{participant_id}/{incarnation}/{slot}/{packet_digest}', verifier.FORK, 2),
        ('ownership', 'proof-assignment-source/{object_id}', S.ASSIGNMENT_CUT, 2),
    ]
    # V2 effect partitions mount the original v1 member/projection row schemas.
    for domains, template, schema in (
        (tuple(d for d in S.DOMAINS if d != 'members'), 'pterm/{participant_id}', M.PARTICIPANT_TERM),
        (tuple(d for d in S.DOMAINS if d != 'members'), 'auth/{participant_id}/{incarnation}', M.AUTH_KEY),
        (tuple(d for d in S.DOMAINS if d != 'members'), 'sess/{participant_id}', M.SESSION_RECORD),
        (('members',), 'revoke/{revoke_id}', M.SUPERSESSION_RECORD),
        (S.DOMAINS, 'revoke-ack/{revoke_id}', M.PROJECTION_ACK),
    ):
        rows.append((domains, template, schema, 2))
    return tuple(rows)


def _identity(template, row):
    try:
        return re.sub(r'\{([a-z_]+)\}', lambda m: _text(row[m[1]]), template)
    except KeyError:
        # An absent identity field is not a key wildcard.
        raise DynError(D.RECORD_REJECTED, 'source schema lacks key identity') from None


def _key_pattern(template):
    return re.sub(r'\{[a-z_]+\}', '[^/]+', re.escape(template).replace(r'\{', '{').replace(r'\}', '}'))


@lru_cache(maxsize=64)
def _compiled_bindings(domain, version):
    """Immutable owning formats only; no key, row, run or verdict is retained."""
    return tuple((template,schema,re.compile(_key_pattern(template)))
        for domains,template,schema,minimum in bindings()
        if domain in ((domains,) if type(domains) is str else domains) and version>=minimum)


def _cursor_target(element, source_rows, run_object, indexed=None):
    """Bind a T58 cursor to the exact local copied row, not its destination shard."""
    from mesh.control import members as M
    from mesh.control.projection import SOURCE_COPY
    from mesh.control.services.placement import source_copy_digest
    require(source_rows is not None, 'projection cursor needs its combined source cut')
    key = element['k'][len('source/'):]
    target = 'src/' + key if key.startswith('member/') else key
    if indexed is None:
        matches = [e for e in source_rows if (e['domain'], e['partition'], e['k']) ==
                   (element['domain'], element['partition'], target)]
        require(len(matches) == 1, 'projection cursor target missing or ambiguous')
        target_raw = matches[0]['row']
    else:
        target_raw = indexed[element['domain'], element['partition']].get(target)
        require(target_raw is not None, 'projection cursor target missing or ambiguous')
    if element['domain'] == 'members' and key.startswith('terminal-slot/'):
        value=M.TERMINAL_SLOT.decode(target_raw)
        original=[e['row'] for e in source_rows if (e['domain'],e['partition'],e['k']) == ('ownership','0',key)]
        cursor=M.PROJECTION_CURSOR.decode(element['row'])
        require(original == [target_raw] and key == 'terminal-slot/'+value['reservation_id']
            and cursor['source_partition'] == '0' and cursor['source_lineage'] == run_object['lineage_id']
            and cursor['source_generation'] == cursor['floor_generation'] == 1,'original terminal source/cursor differs')
        source=dict(domain='ownership',partition='0',lineage_id=cursor['source_lineage'],generation=1,
            revision=cursor['source_revision'],decision_digest=cursor['source_digest'],dependencies=cursor['dependencies'])
        payload=dict(key=key,value=target_raw,source=source,**S.binding_of(run_object))
        phash=T.payload_hash(payload);q=T.q_key('copy',phash.hex())
        receipts=[e['row'] for e in source_rows if (e['domain'],e['partition'],e['k']) == ('members','0','op/'+q)]
        require(len(receipts) == 1,'original terminal T58 receipt missing')
        receipt=S.OPERATION_RECEIPT.decode(receipts[0]);_receipt(receipt,q,run_object)
        require(receipt['payload_hash'] == phash and key in receipt['affected_keys']
            and element['k'] in receipt['affected_keys'],'original terminal import receipt differs')
        return
    schema = {'member': M.SOURCE_MEMBER, 'owner-eligibility': M.OWNER_ELIGIBILITY,
        'owner-evidence': S.OWNER_CAPABILITY_SOURCE, 'relay-copy': SOURCE_COPY,
        'relay-eligibility': S.RELAY_ELIGIBILITY_SOURCE, 'productive-work': S.PRODUCTIVE_WORK_EVIDENCES,
        'admission-decision': S.ADMISSION_DECISION, 'proven-window': S.PROVEN_G_WINDOW,
        'issue': S.ISSUED_RANGE_SOURCE, 'terminal-work': S.TERMINAL_WORK,
        'async-source': S.ASYNC_SOURCE, 'cpu-work-batch': S.CPU_WORK_BATCH, 'cpu-screen-cut': S.CPU_SCREEN_CUT,
        'cpu-handoff-input': S.CPU_HANDOFF_INPUT, 'policy': S.POLICY_COPIES}.get(key.split('/')[0])
    require(schema is not None, 'unregistered cursor target')
    value = schema.decode(target_raw)
    if key.startswith(('member/', 'owner-eligibility/', 'owner-evidence/', 'proven-window/')):
        require(key.split('/')[1] == value['participant_id'], 'projection cursor target subject differs')
    if key.startswith('relay-eligibility/'):
        require(key.split('/')[1] == value['peer_id'].hex(), 'projection cursor target peer differs')
    cursor = M.PROJECTION_CURSOR.decode(element['row'])
    # Original MembersProjection._cursor and copy_value use origin shard 0,
    # including when the destination ownership/placement shard is nonzero.
    require(cursor['source_partition'] == '0' and cursor['source_lineage'] == run_object['lineage_id']
            and cursor['floor_generation'] >= cursor['source_generation'], 'projection cursor origin differs')
    generation = value.get('source_generation', value.get('policy_seq'))
    require(cursor['source_generation'] == generation, 'projection cursor generation differs')
    for field in ('source_revision', 'dependencies'):
        if field in value:
            require(cursor[field] == value[field], 'projection cursor '+field+' differs')
    if key.startswith(('member/', 'owner-eligibility/')):
        require(cursor['source_digest'] == value['source_digest'], 'projection cursor subject digest differs')
    if key.startswith('cpu-work-batch/') or key == 'cpu-screen-cut':
        require(cursor['source_digest'] == value['source_digest']
            and cursor['floor_generation'] == cursor['source_generation'], 'CPU batch cursor differs')
    if key == 'policy':
        require(cursor['source_digest'] == ids.sha256(target_raw), 'policy cursor digest differs')
    if key.startswith('relay-copy/'):
        require(cursor['source_digest'] in (value['payload_digest'], source_copy_digest(value)), 'relay cursor digest differs')
    return value


def _receipt(row, q, run_object):
    S.OPERATION_RECEIPT.validate(row)
    require(row['q'] == q and row['term'] > 0, 'receipt key/q/term differs')
    require(row['decision_digest'] == T.payload_hash({k: row[k] for k in
        ('q', 'payload_hash', 'result', 'affected_keys')}), 'receipt decision digest differs')
    require(len(row['affected_keys']) == len(set(row['affected_keys'])), 'duplicate receipt effect')
    for key in row['affected_keys']:
        require(key and not key.startswith('/') and all(S._COMPONENT.fullmatch(x) for x in key.split('/')),
                'receipt affected key is outside partition')
    if run_object is not None:
        require(S.binding_of(row) == S.binding_of(run_object), 'receipt run differs')


_CUT_CHAIN = ('validator-set-chain', '')    # where one snapshot's index keeps the chain its link rows make


def _cut_validator_chain(run_object, element, source_rows, indexed):
    """The validator chain of the cut under judgement (``validator_set.chain_of_cut``): built once per
    indexed snapshot, never kept beyond it. A row judged alone (no cut beside it) has only itself."""
    from mesh.control import validator_set as _VS
    if indexed is not None and _CUT_CHAIN in indexed:
        return indexed[_CUT_CHAIN]
    if indexed is not None:
        members = indexed.get((_VS.CUT_DOMAIN, '0'), {})
    else:
        members = {row['k']: row['row'] for row in (source_rows if source_rows is not None else [element])
                   if row['domain'] == _VS.CUT_DOMAIN and row['partition'] == '0'}
    chain = _VS.chain_of_cut(run_object, {k: v for k, v in members.items() if k.startswith(_VS.CUT_PREFIX)})
    if indexed is not None:
        indexed[_CUT_CHAIN] = chain
    return chain


def validate_source_row(element, *, run_object=None, keys=None, control_key=None, route_spec=None, source_rows=None, _validated=False, read_checkpoint=None):
    """Validate one combined-source element, without asserting acceptance."""
    return _validate_source_row(element, run_object=run_object, keys=keys, control_key=control_key,
        route_spec=route_spec, source_rows=source_rows, _validated=_validated, indexed=None, read_checkpoint=read_checkpoint)


def _validate_snapshot_rows(rows, *, run_object, keys, control_key, route_spec, read_checkpoint=None):
    """The caller owns this decoded canonical snapshot and its verified route.

    Snapshot grammar guarantees a unique key per partition. The index holds
    the original row bytes. Work, certificate, cursor and receipt checks still
    run for every reference.
    """
    indexed = {}
    for row in rows:
        indexed.setdefault((row['domain'], row['partition']), {})[row['k']] = row['row']
    for row in rows:
        _validate_source_row(row, run_object=run_object, keys=keys, control_key=control_key,
            route_spec=route_spec, source_rows=rows, _validated=True, indexed=indexed, read_checkpoint=read_checkpoint)


def _validate_source_row(element, *, run_object, keys, control_key, route_spec, source_rows, _validated, indexed, read_checkpoint):
    if not _validated:
        S.snapshot_bytes([element])
    if source_rows is not None:
        if not _validated:
            S.snapshot_bytes(source_rows)
        if indexed is None:
            included = element in source_rows
        else:
            included = indexed.get((element['domain'], element['partition']), {}).get(element['k']) == element['row']
        require(included, 'row is outside the supplied combined source cut')
    service_rows = None if indexed is None else indexed.get(('services', '0'), {})
    domain, partition, key = (element[k] for k in ('domain', 'partition', 'k'))
    version = 1 if run_object is None else (run_object if _validated else S.RUN_OBJECTS.validate(run_object))['v']
    require(all(S._COMPONENT.fullmatch(part) for part in key.split('/')), 'source key component')
    if version == 1 or run_object is not None and 'cluster_geneses_cid' not in run_object:
        require(partition == '0', 'source partition is outside singleton run')
    else:
        from mesh.control import genesis as G
        require(route_spec is not None, 'sharded source needs authenticated route spec')
        if not _validated:
            G.verify_route_spec(run_object, route_spec)
        require((domain, partition) in {(r['domain'], r['partition']) for r in route_spec}, 'source partition is outside run')
    # Apply exactly the publisher's inventory policy as well as the binding.
    # Gate two-tier head predicate on learner_tier so tier-off matches base 589306942 identically.
    from mesh.control import learner_tier as _LT, open_admission as _OA, validator_set as _VS
    from mesh.control.heads import (READ_SOURCE_KEYS, READ_SOURCE_PREFIXES, V2_EFFECT_SOURCE_PREFIXES,
        SNAPSHOT_SOURCES, CPU_R1_SOURCE_PREFIXES, cpu_r1_export, cpu_retirement_source,
        services_replay_source, head_source_key_included,
        parse_grant_shard_counters_key, grant_shard_counters_source_included)
    from mesh.control.native_faa_paging import checkpoint_samples, work_certificate_schema
    from mesh.control.native_departure_policy import exports as native_departure_export
    from mesh.control.native_training_policy import exports as native_training_export
    from mesh.control.native_owner_seal import exports as native_owner_seal
    from mesh.control.native_training_source import exports as native_training_source_export
    from mesh.control.native_trunk_model import exports as native_trunk_export
    if _LT.is_enabled(run_object):
        sharded_cut = version == 2 and run_object is not None and 'cluster_geneses_cid' in run_object
        require(
            head_source_key_included(
                run_object,
                domain,
                key,
                version=version,
                cpu_r1=cpu_r1_export(run_object),
                sharded=sharded_cut,
                raw=element['row'],
            ),
            'source key/domain is not exported',
        )
    else:
        require(any(domain in ds and key.startswith(p) for ds, p in SNAPSHOT_SOURCES.values())
            or key in READ_SOURCE_KEYS.get(domain, ()) or key.startswith(READ_SOURCE_PREFIXES.get(domain, ()))
            or grant_shard_counters_source_included(run_object, domain, key)
            or domain == 'relays' and key.startswith('relay/')
            or version == 2 and (key.startswith(V2_EFFECT_SOURCE_PREFIXES.get(domain, ()))
                or services_replay_source(domain, key, element['row']))
            or cpu_r1_export(run_object) and (domain == 'members' and key.startswith(CPU_R1_SOURCE_PREFIXES)
                or cpu_retirement_source(domain, key, element['row']))
            or version == 2 and native_departure_export(run_object, domain, key)
            or version == 2 and native_training_export(run_object, domain, key)
            or version == 2 and native_owner_seal(run_object, domain, key)
            or version == 2 and native_training_source_export(run_object, domain, key)
            or version == 2 and domain == 'services' and checkpoint_samples(run_object) and key.startswith('native-faa-work-cert/')
            or version == 2 and native_trunk_export(run_object, domain, key)
            or version == 2 and 'native_ready_groups' in run_object and domain == 'ownership'
                and key.startswith('native-ready-group/')
            or version == 2 and key == 'policy'
            or _OA.is_enabled(run_object) and domain == 'members' and key == _OA.KEY_LOG_HEAD
            or _VS.cut_exports(run_object, domain, key)
            or version == 2 and 'cluster_geneses_cid' in run_object and key in ('lineage', 'genesis', 'route', 'policy'),
            'source key/domain is not exported')
    raw, row = element['row'], cbor.decode(element['row'])
    if domain == 'members' and key.startswith('learner-vouch/'):
        from mesh.control import learner_tier as LT
        require(version == 2 and LT.is_enabled(run_object) and partition == '0', 'learner-vouch requires enabled learner_tier')
        vouch = LT.verify_relay_vouch(raw, run_object=run_object, active_relays=None, check_expiry=False)
        require(key == f"learner-vouch/{vouch['relay_peer_id'].hex()}", 'learner-vouch relay key mismatch')
        return
    if domain == 'members' and key == 'learner-revocation/epoch':
        from mesh.control import learner_tier as LT
        require(version == 2 and LT.is_enabled(run_object) and partition == '0', 'learner-revocation/epoch requires enabled learner_tier')
        require(
            type(row) is dict
            and set(row) == {'v', 'epoch', 'revoked_digest', 'updated_unix_ms'}
            and row['v'] == 1
            and type(row['epoch']) is int
            and row['epoch'] >= 0
            and type(row['revoked_digest']) is bytes
            and len(row['revoked_digest']) == 32
            and type(row['updated_unix_ms']) is int
            and row['updated_unix_ms'] >= 0,
            'corrupt learner-revocation/epoch row',
        )
        return
    if _VS.cut_exports(run_object, domain, key):
        # a validator set link: it is the link of its own sequence in the chain this cut's rows make
        require(partition == '0', 'validator set link outside partition 0')
        chain = _cut_validator_chain(run_object, element, source_rows, indexed)
        links = chain.links()
        require(key in tuple(_VS.cut_key(n) for n in range(1, len(links) + 1))
                and links[int(key[len(_VS.CUT_PREFIX):]) - 1] == raw, 'validator set link row differs from its chain')
        return
    if domain == 'members' and key == _OA.KEY_LOG_HEAD:
        require(_OA.is_enabled(run_object) and partition == '0', 'open-admit-log-head requires enabled open_admission')
        # under sealed validator rotation the head is judged by the chain the links of THIS cut make
        # (this process holds no control store and keeps nothing between cuts)
        chain = _cut_validator_chain(run_object, element, source_rows, indexed) if _VS.enabled(run_object) else None
        _OA.verify_log_head(raw, run_object=run_object, validator_chain=chain)
        return
    if domain == 'grants' and parse_grant_shard_counters_key(key) not in (None, 0):
        from mesh.control import canon_corpus_policy as _CCP
        from mesh.data import grants as G
        s_idx = parse_grant_shard_counters_key(key)
        require(partition == '0' and s_idx is not None and s_idx < _CCP.grant_shard_count(run_object),
                'secondary grant shard counters outside sealed grant_shards')
        decoded = G.COUNTERS.decode(raw)
        require(decoded['term'] > 0 and decoded['served'] == decoded['completed'] + decoded['abandoned'] + decoded['outstanding']
                and decoded['young_outstanding'] <= decoded['outstanding'], 'grant accounting differs')
        return
    if key.startswith('native-member-seal/'):
        from mesh.control.native_owner_seal import SEAL, marker_key, receipt_key
        seal = SEAL.decode(raw)
        require(version == 2 and native_owner_seal(run_object, domain, key) and
            S.binding_of(seal) == S.binding_of(run_object) and source_rows is not None and
            key == marker_key(seal['participant_id'],seal['incarnation']), 'native seal identity differs')
        proof = receipt_key(run_object,seal['participant_id'],seal['incarnation'])
        effects = [e['row'] for e in source_rows if (e['domain'],e['partition'],e['k']) == (domain,partition,proof)]
        require(len(effects) == 1 and key in S.OPERATION_RECEIPT.decode(effects[0])['affected_keys'],
            'native seal lacks original members receipt')
        return
    if key.startswith(('native-trained-publication-', 'native-original-verifier/')):
        require(version == 2 and domain == 'ownership' and partition == '0' and source_rows is not None,
                'native trained publication requires the complete ownership source')
        from mesh.runtime.native_trained_history import validate_source
        validate_source(element, run_object, source_rows)
        return
    if key.startswith('native-first-publication-time/'):
        from mesh.runtime.native_first_proof import PUBLICATION_TIME, time_key
        stamp = PUBLICATION_TIME.decode(raw)
        require(version == 2 and domain == 'ownership' and element['partition'] == '0' and
            run_object.get('native_initialization', {}).get('v') == 3 and
            S.binding_of(stamp) == S.binding_of(run_object) and stamp['block'] < 128 and
            key == time_key(stamp['block']), 'native first publication stamp differs')
        return
    if key.startswith('native-fold-packet/'):
        from mesh.runtime.native_fold_packet import validate_source
        validate_source(element, run_object, source_rows)
        return
    if key.startswith('proof-trained-w6-'):
        require(version == 2, 'trained W6 requires the signed native policy')
        from mesh.runtime.native_trained_w6 import validate_source
        validate_source(element, run_object, source_rows)
        return
    if key.startswith(('proof-trained-observation/', 'proof-trained-input/', 'proof-trained-parent/')):
        require(version == 2, 'trained observation requires the signed native policy')
        from mesh.runtime.native_fold_observation_store import validate_source
        validate_source(element, run_object, source_rows)
        return
    if key.startswith('proof-trained-'):
        require(version == 2, 'trained verifier rows require the signed native policy')
        from mesh.control.services.native_trained_verifier import validate_source
        validate_source(element, run_object, source_rows)
        return
    if key.startswith(('op/native-trained-verifier.', 'op/native-fold-packet.', 'op/native-fold-observation.', 'op/native-trained-proof.')):
        require(version == 2 and domain == 'ownership' and partition == '0' and
            run_object.get('native_initialization', {}).get('v') == 3 and 'native_fold_round' in run_object,
            'trained verifier receipt outside its signed round and roster')
    if key.startswith(('op/native-first-verifier.', 'op/native-first-proof.')):
        require(version == 2 and domain == 'ownership' and element['partition'] == '0' and
            run_object.get('native_initialization', {}).get('v') == 3,
            'native first-fold receipt outside its signed verifier policy')
    if version == 2 and domain == 'ownership' and key.startswith('proof-first-'):
        from mesh.runtime.native_first_proof import validate_source
        validate_source(element, run_object, source_rows)
        return
    if version == 2 and native_training_source_export(run_object, domain, key):
        from mesh.control.native_training_source import validate_row
        validate_row(element, run_object, source_rows)
        return
    if version == 2 and native_training_export(run_object, domain, key):
        from mesh.data.native_training import validate_source
        validate_source(element, run_object, source_rows, read_checkpoint=read_checkpoint)
        return
    if version == 2 and native_departure_export(run_object, domain, key):
        from mesh.runtime.native_departure_sources import validate_source
        validate_source(element, run_object, source_rows)
        return
    if version == 2 and domain == 'members' and key.startswith(('native-retire-request/','native-departure-proof/')):
        from mesh.runtime.native_departure import validate_source
        validate_source(element, run_object, source_rows)
        return
    if version == 2 and domain == 'members' and key.startswith('revoke-ack/') and key.count('/') == 2:
        _validate_imported_revoke_ack(raw, key, partition, run_object, route_spec)
        return
    if version == 2 and domain == 'members' and key.startswith(('cpu-retire-request/','cpu-departure-proof/')):
        from mesh.runtime import cpu_departure as P, cpu_handoff as I
        require(run_object is not None and 'cpu_ownership' in run_object and source_rows is not None,
            'CPU departure requires its original signed run/source')
        if key.startswith('cpu-retire-request/'):
            body=P.verify_request(raw,run_object)
            require(key == P.request_key(body),'CPU retirement source selector differs')
            from mesh.control import controls,members as M
            order=controls.ORDER.decode(body['order'])
            rid=M.digest(dict(pid=body['participant_id'],reason='retire',seq=order['order_seq'],incarnation=1))[:16].hex()
            q=T.q_key('fence',rid)
            semantic=dict(participant_id=body['participant_id'],incarnation=1,signed_request=raw)
            # Members._fence commits the request, the revoked term and both
            # deletions together. Lease expiry alone can also remove a session.
            pid = body['participant_id']
            affected = {key, S.rest('part', pid), S.rest('pterm', pid), S.rest('fence', pid, 1),
                S.rest('revoke', rid), S.rest('sess', pid), S.rest('heartbeat', pid)}
        else:
            body=P.PROOF.decode(envelope.open_envelope(raw)['body'])
            P.PROOF.decode(envelope.verify('cpu-departure-proof',raw,
                I.subject(run_object,body['observer_pid'])['node_pubkey']).body_bytes)
            request=P.verify_request(body['request'],run_object)
            require(S.binding_of(body) == S.binding_of(run_object) and key == P.proof_key(request)
                and (body['participant_id'],body['incarnation']) == (request['participant_id'],1)
                and body['observer_pid'] != body['participant_id'] and body['observer_inc'] == 1,
                'CPU departure proof identity differs')
            matches=[e['row'] for e in source_rows if (e['domain'],e['partition'],e['k']) ==
                ('members','0',P.request_key(request))]
            require(matches == [body['request']],'CPU departure proof changed original request')
            from mesh.control.controls import ORDER
            q=T.q_key('cpu-departure-proof',body['participant_id'],ORDER.decode(request['order'])['order_id'])
            semantic=dict(signed=raw)
            affected = {key}
        receipts=[e['row'] for e in source_rows if (e['domain'],e['partition'],e['k']) == ('members','0','op/'+q)]
        require(len(receipts) == 1,'CPU departure source lacks its original members receipt')
        receipt=S.OPERATION_RECEIPT.decode(receipts[0]);_receipt(receipt,q,run_object)
        require(receipt['result'] == 'OK' and receipt['payload_hash'] == T.payload_hash(semantic)
            and affected.issubset(receipt['affected_keys']),
            'CPU departure source differs from original members effect')
        return
    if domain == 'grants' and (key.startswith('request-index/') or key.startswith('replay/grant-results/')):
        from mesh.data import grants as G
        if key.startswith('request-index/'):
            require(re.fullmatch(r'request-index/[0-9a-f]{64}/[1-9][0-9]*', key) is not None, 'request index key')
            row = G.REQUEST_INDEX.decode(raw)
            replies = row['replies']
        else:
            require(re.fullmatch(r'replay/grant-results/grants\.[0-9a-f]{64}\.[1-9][0-9]*/(?:0|[1-9][0-9]*)', key) is not None,
                    'archived grant result key')
            G.validate_saved_reply(row)
            replies = [row]
        for reply in replies:
            grant = reply['range']
            if run_object is not None:
                G.validate_range_binding(grant, run_object)
            expected = (S.rest('request-index', grant['participant_id'], grant['incarnation'])
                if key.startswith('request-index/') else S.rest('replay', 'grant-results',
                    G.DataAuthority.scope(grant['participant_id'], grant['incarnation']), reply['request_seq']))
            require(key == expected, 'retained grant reply subject/sequence differs')
        return
    # Projection cursor rows intentionally have no subject field. Their key
    # names the copied row, and their source lineage/partition is typed below.
    if version == 2 and domain == 'services' and key.startswith('verification/') and key not in ('verification/accounting', 'verification/seed'):
        from mesh.control.services import verifier as V
        policy = V.verification_policy(run_object)
        if key == 'verification/policy':
            V.validate_policy_projection(row, run_object)
            return
        if key.startswith(('verification/selection/', 'verification/verdict/')):
            parts = key.split('/')
            require(len(parts) == 3 and ids.is_hex32(parts[2]), 'verification result key')
            schema = V.SELECTION if parts[1] == 'selection' else S.VERIFICATION_DECISION
            schema.validate(row)
            require(source_rows is not None, 'verification result needs assignment cut')
            rows = {e['k']: e['row'] for e in source_rows if (e['domain'], e['partition']) == (domain, partition)}
            assignment_key = 'verification/grant/' + (row['duplicate_grant_id'] if parts[1] == 'selection' else parts[2])
            require(assignment_key in rows, 'verification assignment missing')
            assignment = V.GRANT_ASSIGNMENT.decode(rows[assignment_key])
            require(assignment['original_grant_id' if parts[1] == 'selection' else 'duplicate_grant_id'] == parts[2],
                    'verification result/assignment identity differs')
            require(assignment['policy_digest'] == V.digest(policy) and assignment['verifier_pid'] in policy['trusted_verifiers'],
                    'verification result policy/worker differs')
            return
        if key.startswith('verification/tally/'):
            require(re.fullmatch(r'verification/tally/[0-9a-f]{64}/[1-9][0-9]*', key) is not None, 'verification tally key')
            row = V.TALLY.decode(raw)
            require(row['policy_digest'] == V.digest(policy), 'verification tally policy differs')
            return
        # Remaining registered variants are still dispatched by their owning
        # descriptor below; unknown subfamilies remain refusals.
        candidates = [(t, s) for ds, t, s, v in bindings() if ds == 'services'
            and t.startswith('verification/') and re.fullmatch(_key_pattern(t), key)]
        require(bool(candidates), 'unregistered verification row')
        template, schema = candidates[0]
    elif version == 2 and domain == 'services' and key.startswith('native-faa-work-cert/'):
        from mesh.runtime.native_faa_work_source import from_snapshot
        require(checkpoint_samples(run_object) and partition == '0', 'native FAA certificate policy or partition differs')
        from_snapshot(run_object, source_rows, service_rows, key.split('/')[1])
        schema, template = work_certificate_schema(run_object), 'native-faa-work-cert/{work_id}'
    elif version == 2 and domain == 'services' and key.startswith('cpu-faa-work-cert/'):
        require(re.fullmatch(r'cpu-faa-work-cert/[0-9a-f]{64}',key) is not None,
            'CPU FAA certificate key')
        schema,template = S.CPU_FAA_WORK_CERT,'cpu-faa-work-cert/{work_id}'
    elif domain == 'services' and key.startswith(('productive-work/', 'admission-decision/')) and len(key.split('/')) == 2:
        # These owners allocate an opaque import selector (work_key / decision_suffix).
        # It is not a second participant/work id. The accepted cut and its
        # exact selector bind the key; the owner schema binds the typed subject.
        schema = (S.PRODUCTIVE_WORK_EVIDENCES if version == 2 else S.PRODUCTIVE_WORK_EVIDENCE
                  ) if key.startswith('productive-work/') else S.ADMISSION_DECISION
        row = schema.decode(raw)
        require(source_rows is not None and run_object is not None, 'allocated import needs its source cursor and run')
        cursor_key = 'source/' + key
        cursors = [e for e in source_rows if (e['domain'], e['partition'], e['k']) == (domain, partition, cursor_key)]
        require(len(cursors) == 1, 'allocated import cursor missing or ambiguous')
        _cursor_target(cursors[0], source_rows, run_object, indexed)
        if key.startswith('productive-work/') and re.fullmatch('[0-9a-f]{64}', key.split('/')[1]) and 'work_id' in row:
            require(key.split('/')[1] == row['work_id'].hex(), 'work id key differs')
        template = None  # The original owner allocates this selector; cursor proof binds it.
    elif version == 2 and domain == 'ownership' and key.startswith(('verifier/', 'proof-cursor/', 'proof-import/')):
        from mesh.control import members as M
        from mesh.control.services.replicas import PROOF_CURSOR, PROOF_IMPORT
        parts = key.split('/')
        require(source_rows is not None and len(parts) >= 2, 'proof needs its original combined assignment cut')
        object_id = parts[1]
        rows = {e['k']: e['row'] for e in source_rows if (e['domain'], e['partition']) == (domain, partition)}
        assignment_raw = rows.get('proof-assignment/' + object_id)
        if parts[0] == 'verifier' and run_object.get('native_initialization', {}).get('v') == 3:
            from mesh.runtime import native_trained_history as history
            if object_id.isascii() and object_id.isdigit() and len(object_id) <= 3:
                block = int(object_id)
                if history.time_key(block) in rows:
                    from mesh.runtime.native_first_proof import PUBLICATION_TIME
                    from mesh.control.services.native_trained_verifier import keys as assignment_keys
                    stamp = PUBLICATION_TIME.decode(rows[history.time_key(block)])
                    history.validate_source(element, run_object, source_rows)
                    assignment_raw = rows.get(assignment_keys(stamp['run_object_cid'], block)[0])
        require(assignment_raw is not None, 'proof assignment is missing')
        assignment = S.ASSIGNMENT_EVIDENCE.decode(assignment_raw)
        require(assignment['object_id'] == object_id and S.binding_of(assignment) == S.binding_of(run_object), 'proof assignment differs')
        if parts[0] == 'verifier':
            require(len(parts) == 2, 'verifier key')
            members = [e for e in source_rows if e['domain'] == 'members'
                       and e['k'] == 'part/' + assignment['verifier_pid']]
            require(len(members) == 1, 'verifier member key is missing or ambiguous')
            member = M.PARTICIPANT_RECORD.decode(members[0]['row'])
            require(member['participant_id'] == assignment['verifier_pid'] and member['incarnation'] == assignment['verifier_inc'],
                    'verifier member identity differs')
            signed = envelope.verify('candidate-preimage', raw, member['node_pubkey'])
            raw, row = signed.body_bytes, signed.body
            require(row.get('assignment_cid') == ids.cid(assignment_raw)
                    and row.get('term') == assignment['term'] and row.get('policy_cid') == assignment['policy_cid']
                    and len(row.get('rank_digests', [])) == run_object['rank_count'], 'candidate assignment differs')
            schema, template = S.CANDIDATE_PREIMAGE, 'verifier/{object_id}'
        elif parts[0] == 'proof-cursor':
            require(len(parts) == 5 and re.fullmatch('[0-9a-f]{64}', parts[3]) is not None
                    and parts[4] in (str(assignment['owner_inc']), str(assignment['verifier_inc']))
                    and (parts[3], parts[4]) in ((assignment['owner_pid'], str(assignment['owner_inc'])),
                        (assignment['verifier_pid'], str(assignment['verifier_inc']))), 'proof cursor receiver differs')
            row = PROOF_CURSOR.decode(raw)
            require(row['assignment_cid'] == ids.cid(assignment_raw)
                    and parts[2] == ids.sha256(assignment_raw).hex(), 'proof cursor assignment differs')
            schema, template = PROOF_CURSOR, key
        else:
            require(len(parts) == 3, 'proof import key')
            row = PROOF_IMPORT.decode(raw)
            require(row['attempt_id'] == parts[2] and row['assignment_cid'] == ids.cid(assignment_raw)
                    and 'verifier/' + object_id in rows
                    and row['proof_digest'] == ids.sha256(rows['verifier/' + object_id]), 'proof import identity differs')
            schema, template = PROOF_IMPORT, key
    elif version == 2 and domain == 'members' and key.startswith('terminal-slot/'):
        from mesh.control import members as M
        value=M.TERMINAL_SLOT.decode(raw)
        require(key == 'terminal-slot/'+value['reservation_id'] and 'cpu_ownership' in run_object,
            'CPU imported terminal selector differs')
        require(value['state'] == 'RELEASED' and value['decision_digest'] == M.digest(
            {k:v for k,v in value.items() if k != 'decision_digest'}),'CPU terminal decision differs')
        _cursor_target(dict(element,k='source/'+key,row=next((e['row'] for e in source_rows if
            (e['domain'],e['partition'],e['k']) == ('members','0','source/'+key)),b'')),source_rows,run_object)
        return
    elif version == 2 and domain == 'ownership' and key in ('safe-point/0','capacity-copy') or (
            version == 2 and domain == 'ownership' and key.startswith(('reservation-copy/','donor-slot/','target-slot/','terminal-slot/'))):
        from mesh.control import members as M
        from mesh.control.projection import SOURCE_COPY
        from mesh.control.services.planner import SLOT
        require('cpu_ownership' in run_object,'CPU handoff copies need signed policy')
        if key == 'safe-point/0':
            from mesh.runtime import cpu_handoff as I
            point=S.CPU_HANDOFF_SAFE_POINT.decode(envelope.open_envelope(raw)['body'])
            schema=S.CPU_HANDOFF_SAFE_POINT
            row=schema.decode(envelope.verify('cpu-handoff-safe-point',raw,
                I.subject(run_object,point['participant_id'])['node_pubkey']).body_bytes)
            require(S.binding_of(row) == S.binding_of(run_object),'CPU safe point run differs')
            I.require_recipe_boundary(run_object, row['optimizer_steps'])
            return
        schema = SOURCE_COPY if key == 'capacity-copy' else M.CAPACITY_RESERVATION if key.startswith('reservation-copy/') else M.TERMINAL_SLOT if key.startswith('terminal-slot/') else SLOT
        row=schema.decode(raw)
        if key == 'capacity-copy':
            require(row['copy_kind'] == 'capacity' and row['source_domain'] == 'members'
                and row['source_partition'] == '0' and row['source_lineage'] == run_object['lineage_id'],
                'CPU capacity source differs')
        elif key.startswith('reservation-copy/'):
            require(key == 'reservation-copy/'+row['reservation_id'],'CPU reservation selector differs')
        elif key.startswith('terminal-slot/'):
            require(key == 'terminal-slot/'+row['reservation_id'],'CPU terminal selector differs')
        else:require(key.split('/')[1] == row['participant_id'],'CPU slot selector differs')
        return
    elif key.startswith('source/') and (version == 2 or domain == 'services'
            and key.startswith(('source/productive-work/', 'source/admission-decision/'))):
        from mesh.control import members as M
        require(re.fullmatch(r'source/(member|owner-eligibility)/[0-9a-f]{64}', key) is not None
                or re.fullmatch(r'source/(relay-copy|relay-eligibility)/[0-9a-f]{76}', key) is not None
                or re.fullmatch(r'source/(productive-work|admission-decision)/[A-Za-z0-9_.:*-]{1,200}', key) is not None
                or re.fullmatch(r'source/proven-window/[0-9a-f]{64}/[1-9][0-9]*/[1-9][0-9]*', key) is not None
                or re.fullmatch(r'source/(issue/[0-9a-f]{32}|(terminal-work|async-source)/[0-9a-f]{64})', key) is not None
                or re.fullmatch(r'source/owner-evidence/[0-9a-f]{64}', key) is not None
                or re.fullmatch(r'source/cpu-work-batch/[0-9a-f]{64}/1', key) is not None
                or domain == 'members' and re.fullmatch(r'source/terminal-slot/(donor|target)-[0-9a-f]{32}',key) is not None
                or key in ('source/policy','source/cpu-screen-cut','source/cpu-handoff-input/0'), 'unregistered projection cursor key')
        schema, template = M.PROJECTION_CURSOR, key
        _cursor_target(element, source_rows, run_object, indexed)
        template = None
    elif version == 2 and key.startswith('relay-copy/') and domain in S.DOMAINS:
        from mesh.control.projection import SOURCE_COPY
        from mesh.control.services.placement import source_copy_digest
        peer = bytes.fromhex(key.split('/')[1])
        S._check_scalar('peer', S.PEER_ID, peer)
        row = SOURCE_COPY.decode(raw)
        require(row['copy_kind'] == 'relay' and row['source_domain'] == 'relays'
                and row['payload_cid'] == ids.CID_PREFIX + row['payload_digest']
                and row['decision_digest'] == source_copy_digest(row), 'relay source copy differs')
        schema, template = SOURCE_COPY, 'relay-copy/' + peer.hex()
    elif version == 2 and key.startswith('receipt/') and domain in ('ownership', 'placement', 'services'):
        from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
        row = RECEIPT_SET.decode(raw)
        kind = row['object_kind']
        if kind == 'fold':
            require('q' in row and 'attempt_id' not in row and 'version' not in row, 'fold receipt identity')
            template = 'receipt/{object_kind}/{q}'
        elif kind in ('manifest', 'ready'):
            require('attempt_id' in row and 'q' not in row and 'version' not in row, 'handoff receipt identity')
            template = 'receipt/{object_kind}/{object_id}/{attempt_id}'
        elif kind == 'faa-packet' and checkpoint_samples(run_object):
            from mesh.runtime.native_faa_work_source import from_snapshot
            require(domain == 'services' and partition == '0', 'native FAA packet receipt home differs')
            from_snapshot(run_object, source_rows, service_rows, row['object_id'])
            template = 'receipt/{object_kind}/{object_id}/{version}'
        elif kind == 'faa-packet':
            require(domain == 'services' and run_object is not None and 'cpu_lifecycle' in run_object
                and row.get('version') == 0 and 'q' not in row and 'attempt_id' not in row,
                'CPU FAA packet receipt identity')
            from mesh.runtime.cpu_faa_closure import _verify_work
            from mesh.runtime.cpu_faa_import import cert_key
            from mesh.runtime import cpu_faa_packets as F
            # The owning import supplies its exact work/certificate and both
            # original relay signatures in this same accepted source cut.
            require(source_rows is not None, 'CPU FAA packet source missing')
            by_key = service_rows
            if by_key is None:
                from mesh.runtime.cpu_faa_closure import source_rows as index_services
                by_key = index_services(source_rows)
            work_raw = by_key.get('productive-work/'+row['object_id'])
            work = _verify_work(work_raw, run_object, source_rows, by_key)
            cert,_,_ = F.verify_certificate(by_key[cert_key(work)],run=run_object)
            require(F.receipt_set(run_object,cert['work'],cert['metadata'],row['receipt_bytes']) == raw,
                'CPU FAA packet signed copies differ')
            template = 'receipt/{object_kind}/{object_id}/{version}'
        elif kind == 'faa':
            require('version' in row and 'q' not in row and 'attempt_id' not in row, 'FAA receipt identity')
            template = 'receipt/{object_kind}/{object_id}/{version}'
        else:
            raise DynError(D.RECORD_REJECTED, 'unregistered receipt kind')
        require(row['count'] == len(row['receipt_bytes']) == len(row['replica_ids']) == len(row['failure_domains'])
                and row['cid'] == ids.cid(cbor.encode(row['receipt_bytes'])), 'receipt extent/digest')
        schema = RECEIPT_SET
    elif version == 2 and domain == 'services' and key.startswith('root/faa/'):
        row = S.RETENTION_ROOT.decode(raw)
        require(row['root_kind'] == 'faa' and row['object'] in {'faa/' + n for n in S.FAA_NAMES}, 'FAA retention identity')
        schema, template = S.RETENTION_ROOT, 'root/' + row['object']
        if key.startswith(template+'/'):
            from mesh.runtime.native_faa_round_bundle import retained_record
            rows = {r['k']:r['row'] for r in source_rows or () if (r['domain'],r['partition']) == ('services','0')}
            require(rows.get(key) == raw, 'retained native FAA seed root differs from the accepted source')
            generation = row['term']
            require(generation == row['pin_generation'] > 0, 'retained native FAA root generation differs')
            retained_record(rows, run_object, row['object'].split('/')[1], generation-1)
            template += '/'+str(generation-1)
    elif version == 2 and domain == 'services' and key.startswith('root/aggregation/') and key.count('/') == 3:
        from mesh.runtime.native_faa_round_bundle import verify_projected
        row = S.RETENTION_ROOT.decode(raw)
        name, ordinal = key.split('/')[2:]
        require(row['root_kind'] == 'aggregation' and row['object'] == name and row['term'] == row['pin_generation']
                and ordinal == str(row['term']), 'retained aggregate identity differs')
        rows = {r['k']:r['row'] for r in source_rows or () if (r['domain'],r['partition']) == ('services','0')}
        verify_projected(rows, run_object, name, row['term']+1)
        schema, template = S.RETENTION_ROOT, key
    elif version == 2 and domain == 'members' and key.startswith('admission-queue/launch/'):
        row = S.ADMISSION_QUEUE_STATE.decode(raw)
        require(len(row['entries']) == 1, 'launch reservation needs one entry')
        admission = row['entries'][0]['admission']
        schema, template = S.ADMISSION_QUEUE_STATE, S.rest('admission-queue', 'launch',
            admission['participant_id'], admission['launch_generation'])
    elif key.startswith('replay/archive/') and domain in ('grants', 'services', 'members', 'ownership', 'placement'):
        parts = key.split('/')
        require(len(parts) == 4 and re.fullmatch('[0-9a-f]{4}', parts[2]) is not None
                and re.fullmatch('[0-9]{8}', parts[3]) is not None, 'archive key')
        for entry in T.decode_archive_page(raw):
            S._check_scalar('revision', S.UINT, entry['revision'])
            require(entry['revision'] > 0 and isinstance(entry['q'], str)
                and T.archive_bucket(entry['q']) == parts[2], 'archive bucket/revision')
            _receipt(S.OPERATION_RECEIPT.decode(entry['receipt']), entry['q'], run_object)
        return
    elif domain == 'ownership' and key.startswith('xfer/'):
        from mesh.discovery.records import XFER
        schema = XFER if run_object is None else S.ownership_schema('xfer', run_object)
        template = 'xfer/{block}'
    elif domain == 'ownership' and key.startswith('head/'):
        from mesh.runtime.promotion_adoption import HEAD_RECORD
        schema = HEAD_RECORD
        template = 'head/{block}'
    elif version == 2 and domain == 'placement' and key.startswith('trunk-head/'):
        from mesh.runtime.backbone.dyn_handlers.trunk import HEAD
        schema, template = HEAD, 'trunk-head/{frag}'
    elif version == 2 and key.startswith('ready/') and domain in ('ownership', 'placement', 'services'):
        class SignedReady:
            @staticmethod
            def decode(raw):return decode_ready_source(raw,run_object,source_rows)
        schema, template = SignedReady, 'ready/{block}/{attempt_id}'
    elif version == 2 and domain == 'services' and key == 'run-state':
        from mesh.control.controls import RUN_STATE
        schema, template = RUN_STATE, key
    elif version == 2 and domain == 'services' and key.startswith('readiness/'):
        require(len(key.split('/')) == 2 and ids.cid(raw).hex() == key.split('/')[1], 'readiness CID/key differs')
        # Authenticity is checked with the current control resolver when this
        # row is consumed. This source adapter also validates the full body.
        proof = S.READINESS_PROOF.decode(envelope.open_envelope(raw)['body'])
        require(S.binding_of(proof) == S.binding_of(run_object), 'readiness proof source run differs')
        if keys is not None or control_key is not None:
            require(control_key is not None, 'readiness requires its current certified control key')
            envelope.verify('readiness-proof', raw, control_key)
        return
    elif version == 2 and domain == 'services' and key.startswith('native-faa-preparation/'):
        from mesh.runtime.native_faa_round_staging import STAGED
        # The version belongs to the signed state nested inside the staged
        # record. The receipt and exact canonical key are checked below.
        schema, template = STAGED, key
    elif (version == 2 and domain == 'services' and key.count('/') == 2 and
          key.startswith(('native-faa-assignment/', 'native-faa-assignment-source/'))):
        from mesh.control.native_faa_paging import productive_version
        kind, name, ordinal = key.split('/')
        require(name in S.FAA_NAMES and ordinal.isascii() and ordinal.isdecimal() and len(ordinal) <= 20,
                'invalid FAA assignment coordinates')
        sequence = productive_version(run_object, int(ordinal))
        schema = S.ASSIGNMENT_CUT if kind == 'native-faa-assignment-source' else S.ASSIGNMENT_EVIDENCE
        assigned = schema.decode(raw)
        require(ordinal == str(sequence) and assigned['object_id'] == name and assigned['term'] == sequence+1,
                'native FAA assignment source differs from its sequence')
        if schema is S.ASSIGNMENT_CUT:
            require(assigned['sequence'] == sequence and assigned['role'] == 'verifier' and assigned['kind'] == 'faa'
                    and assigned['generation'] == run_object['standby_policy']['standby_generation'],
                    'native FAA assignment cut differs')
        template = key
    elif version == 2 and key == 'policy':
        schema, template = S.POLICY_COPIES, key
    elif version == 2 and key in ('lineage', 'genesis', 'route') and 'cluster_geneses_cid' in run_object:
        schema = {'lineage': S.LINEAGE_BINDING, 'genesis': S.GENESIS_INSTALL,
                  'route': S.ROUTE_RECORD, 'policy': S.POLICY_COPY_V2}[key]
        template = key
    else:
        candidates = [(t,s) for t,s,pattern in _compiled_bindings(domain,version) if pattern.fullmatch(key)]
        # Some member rows are shared with v2 effect destinations. Select the
        # same owner once, never interpret ambiguity as successful validation.
        if not candidates:
            raise DynError(D.RECORD_REJECTED, f'unregistered source row {domain}/{key}')
        template, schema = min(candidates, key=lambda pair: pair[0].count('{'))
    row = schema.decode(raw)
    if domain == 'members' and key.startswith(('liveness-delta/', 'liveness-relay/')):
        require(cpu_r1_export(run_object) and row['v'] == 1,
            'R1 receipt export requires the authenticated CPU/sim profile')
        if key.startswith('liveness-delta/'):
            require(all(ids.is_hex64(e['participant_id']) and e['incarnation'] > 0
                and e['owner_term'] > 0 and e['heartbeat_seq'] > 0 for e in row['entries']),
                'R1 receipt subject/sequence differs')
    if version == 2 and domain == 'placement' and key.startswith('cpu-trunk-seed/'):
        from mesh.runtime.cpu_trunk_seed import validate_seed_rows
        require(key == 'cpu-trunk-seed/0' and source_rows is not None, 'CPU F seed requires its complete source')
        validate_seed_rows(raw, source_rows, run_object=run_object, partition=partition)
    if domain == 'ownership' and key.startswith('root/aggregation/'):
        require(row['root_kind'] == 'aggregation' and row['term'] == row['pin_generation'] > 0
            and row['cid'] == ids.CID_PREFIX+row['source_decision'], 'aggregation retention identity differs')
    if key.startswith('cpu-work-batch/') or key == 'cpu-screen-cut':
        require(run_object is not None and 'cpu_ownership' in run_object
            and (key == 'cpu-screen-cut' or (row['source_generation'] == S.cpu_batch_steps(run_object, domain)
                and any(s['participant_id'] == row['participant_id'] for s in run_object['cpu_execution']['subjects']))),
            'CPU work batch requires its explicit signed CPU owner policy')
    if domain == 'ownership' and key == 'cpu-owner-bootstrap':
        require(run_object is not None and 'cpu_ownership' in run_object
            and (row['holder_pid'], row['holder_inc'], row['block'], row['own_term']) ==
                (run_object['cpu_ownership']['initial_holder'], 1, 0, 1), 'CPU original owner differs from signed policy')
        q = T.q_key('cpu-owner-bootstrap', ids.cid(S.RUN_OBJECTS.encode(run_object)).hex())
        matches = [] if source_rows is None else [e for e in source_rows if
            (e['domain'], e['partition'], e['k']) == ('ownership', element['partition'], 'op/'+q)]
        require(row['q'] == q and len(matches) == 1, 'CPU original assignment receipt absent')
        receipt = S.OPERATION_RECEIPT.decode(matches[0]['row'])
        _receipt(receipt, q, run_object)
        require(receipt['result'] == 'OK'
            and receipt['payload_hash'] == T.payload_hash({k:v for k,v in row.items() if k not in ('v', 'q')})
            and {'cpu-owner-bootstrap', 'own/0'} <= set(receipt['affected_keys']), 'CPU original assignment effect differs')
    if domain == 'grants' and key.startswith('native-budget/'):
        from mesh.control import open_admission as OA
        _has_exports_or_open = (
            run_object is not None
            and ('native_exports_cid' in run_object or OA.is_open_admission(run_object))
        )
        require(run_object is not None and run_object.get('execution_profile') == 'production'
            and _has_exports_or_open and 'cpu_execution' not in run_object
            and row['capability_limits_cid'] == run_object['capability_limits'],
            'native reservation requires its exact independently qualified production class policy')
    if domain == 'grants' and key.startswith(('cpu-budget/', 'cpu-work/', 'cpu-progress/')):
        require(run_object is not None and run_object.get('execution_profile') in ('cpu', 'sim'),
                'CPU reservation needs the signed test profile')
        subject = next((s for s in run_object.get('cpu_execution', {}).get('subjects', [])
                        if s['participant_id'] == row['participant_id']), None)
        require(subject is not None, 'CPU source subject differs from signed policy')
        if key.startswith('cpu-budget/'):
            require(row['issued_tokens'] <= S.cpu_lifetime_tokens(run_object)
                    and row['measurement_digest'] == ids.sha256(subject['measurement']),
                    'CPU reservation measurement differs from signed policy')
        else:
            require(run_object['cpu_execution']['v'] == 2
                and run_object['cpu_execution']['work_verifier'] == 'bit-exact-cpu-replay-v1', 'CPU canonical work policy absent')
            require(source_rows is not None, 'CPU work needs original committed source rows')
            if key.startswith('cpu-progress/'):
                matches = [e for e in source_rows if (e['domain'], e['partition'], e['k']) ==
                    ('grants', element['partition'], 'cpu-work/'+row['range_id'])]
                require(len(matches) == 1, 'CPU progress lacks its original work')
                result = S.CPU_WORK_RESULT.decode(matches[0]['row'])
                require((result['participant_id'], result['incarnation'], result['capture_seq'], result['after_digest']) ==
                    (row['participant_id'], row['incarnation'], row['capture_seq'], row['state_digest']), 'CPU progress/work differs')
            else:
                from mesh.data.grants import RANGE, validate_range_record, validate_range_binding
                report = S.validate_cpu_work_report(run_object,S.CPU_WORK_REPORTS.decode(
                    envelope.verify('cpu-work-report', row['report'], subject['node_pubkey']).body_bytes))
                measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.open_envelope(subject['measurement'])['body'])
                require(S.binding_of(report) == S.binding_of(run_object)
                    and report['recipe_cid'] == run_object['model']['recipe_cid']
                    and report['package_digest'] == measurement['package_digest']
                    and all(report[k] == row[k] for k in ('participant_id', 'incarnation', 'range_id',
                        'capture_seq', 'before_digest', 'after_digest', 'input_tokens', 'loss'))
                    and report['productive_tokens'] == row['productive_unmasked_tokens'], 'CPU original report differs')
                grant = RANGE.decode(row['grant_bytes'])
                validate_range_record(grant)
                validate_range_binding(grant, run_object)
                require((grant['participant_id'], grant['incarnation'], grant['range_id'], grant['token_count'],
                    grant['remaining_tokens'], grant['part_count']) ==
                    (row['participant_id'], row['incarnation'], row['range_id'], 8, 8, 1), 'CPU original grant differs')
                q = T.q_key('complete', row['range_id'], 0)
                matches = [e for e in source_rows if (e['domain'], e['partition'], e['k']) ==
                    ('grants', element['partition'], 'op/'+q)]
                require(len(matches) == 1, 'CPU work lacks its original completion receipt')
                receipt = S.OPERATION_RECEIPT.decode(matches[0]['row'])
                _receipt(receipt, q, run_object)
                body = dict(range_id=row['range_id'], part=0, tokens=8)
                body.update(payload_hash=T.payload_hash(body), cpu_work=row['report'])
                require(receipt['q'] == q and receipt['result'] == 'OK'
                    and receipt['payload_hash'] == T.payload_hash(body)
                    and {key, S.rest('part', row['range_id'], 0), S.rest('cpu-progress', row['participant_id'], row['incarnation'])}
                        <= set(receipt['affected_keys']), 'CPU completion effect differs')
    if domain == 'grants' and key.startswith('cpu-work-observation/'):
        require(run_object is not None and run_object.get('cpu_execution',{}).get('v') == 2 and source_rows is not None,
            'CPU observation requires its explicit original G source')
        from mesh.control import members as M
        member = M.PARTICIPANT_RECORD.decode(row['member'])
        require(S.binding_of(row) == S.binding_of(run_object)
            and (member['participant_id'],member['incarnation'],member['term'],member['admitted_unix_ms'],member['status']) ==
            (row['participant_id'],row['incarnation'],row['participant_term'],row['admitted_unix_ms'],'live'),
            'CPU observation original admission differs')
        result = [e for e in source_rows if (e['domain'],e['partition'],e['k']) ==
            ('grants',element['partition'],'cpu-work/'+row['range_id'])]
        q = T.q_key('complete',row['range_id'],0)
        receipt = [e for e in source_rows if (e['domain'],e['partition'],e['k']) ==
            ('grants',element['partition'],'op/'+q)]
        require(len(result) == len(receipt) == 1 and ids.cid(result[0]['row']) == row['result_cid'],
            'CPU observation original numerical work/receipt missing')
        value = S.CPU_WORK_RESULT.decode(result[0]['row'])
        validate_source_row(result[0],run_object=run_object,source_rows=source_rows,_validated=True)
        report = S.validate_cpu_work_report(run_object,S.CPU_WORK_REPORTS.decode(
            envelope.open_envelope(value['report'])['body']))
        original = S.OPERATION_RECEIPT.decode(receipt[0]['row'])
        require((value['participant_id'],value['incarnation'],value['capture_seq']) ==
            (row['participant_id'],row['incarnation'],row['capture_seq'])
            and row['completed_unix_ms'] < report['original_deadline_unix_ms']
            and key in original['affected_keys'],'CPU observation not committed in original Complete')
    if key.startswith('range/'):
        from mesh.data.grants import validate_range_record
        validate_range_record(row)
    if domain == 'grants' and key.startswith('grant-index/'):
        parts=key.split('/')
        require(row['active_count'] >= row['young_count'] >= 0 and
            (len(parts) == 3) == ('incarnation' in row),'grant index incarnation/count differs')
    if template is not None:
        require(key == _identity(template, row), 'source key/row identity differs')
    if run_object is not None:
        if all(k in row for k in S.binding_of(run_object)):
            require(S.binding_of(row) == S.binding_of(run_object), 'source run differs')
        if 'binding' in row:
            require(S.binding_of(row['binding']) == S.binding_of(run_object), 'source binding differs')
        if key == 'corpus':
            expected_cid = (run_object['canon_corpus']['manifest_cid']
                            if 'canon_corpus' in run_object else run_object.get('corpus_manifest_cid'))
            require(row['manifest_cid'] == expected_cid, 'source corpus differs')
        if key.startswith('replay/index/'):
            require(row['source_lineage'] == run_object['lineage_id'], 'replay source lineage differs')
            window = run_object['limits']['replay_window_keys'] if version == 2 else run_object['replay_window_keys']
            require(row['live_window'] == window, 'replay window differs')
        if 'source_lineage' in row:
            require(row['source_lineage'] == run_object['lineage_id'], 'projection source lineage differs')
        if key.startswith(('own/', 'head/', 'xfer/', 'assignment/', 'ready/')) and 'block' in row:
            require(row['block'] < run_object['geometry']['B'], 'source block outside run')
            if 'cluster_geneses_cid' in run_object:
                require(S.ownership_home(run_object, route_spec, row['block']) == partition, 'ownership source is outside block home')
        if key == 'route':
            require((row['domain'], row['partition']) == (domain, partition)
                    and row['route_generation'] == run_object['route_generation'], 'source route differs')
    if key == 'counters':
        require(row['term'] > 0 and row['served'] == row['completed'] + row['abandoned'] + row['outstanding']
                and row['young_outstanding'] <= row['outstanding'], 'grant accounting differs')
    if key.startswith('range/') and run_object is not None:
        from mesh.data.grants import validate_range_binding
        validate_range_binding(row, run_object)
        require(row['part_count'] <= run_object['max_parts_per_range']
                and row['token_count'] <= run_object['max_range_tokens'], 'grant exceeds sealed range limits')
    if key.startswith('relay-auth/'):
        require(row['peer_id'] == ids.peer_id(row['pubkey']), 'relay auth key differs')
    if key.startswith(('auth/', 'sess/', 'relay-auth/', 'relay-sess/')):
        require(row.get('term', 1) > 0 and row['lease_id'].isascii() and row['lease_id'].isdecimal()
                and str(int(row['lease_id'])) == row['lease_id'] and 0 < int(row['lease_id']) < 1 << 63,
                'relay role lease/term differs')
    if key.startswith('sess/') and run_object is not None:
        require(len(row['rank_progress']) == run_object['rank_count'], 'session rank geometry differs')
    if key.startswith('op/'):
        _receipt(row, key[3:], run_object)
    if key.startswith('productive-work/'):
        S.validate_productive_work(row)
        if domain == 'services' and checkpoint_samples(run_object):
            from mesh.runtime.native_faa_work_source import from_snapshot
            require(partition == '0' and row['v'] == 2, 'native FAA productive work home or version differs')
            from_snapshot(run_object, source_rows, service_rows, row['work_id'].hex())
        if domain == 'services' and run_object is not None and 'cpu_lifecycle' in run_object:
            from mesh.runtime.cpu_faa_closure import _verify_work
            _verify_work(raw, run_object, source_rows, service_rows)
    if key.startswith('cpu-faa-work-cert/'):
        require(domain == 'services' and run_object is not None and 'cpu_lifecycle' in run_object,
            'CPU FAA certificate outside its signed recipe')
        from mesh.runtime.cpu_faa_closure import _verify_record
        _verify_record('cpu-faa-work-cert', row, run_object, source_rows, service_rows)
    if key.startswith('issue/'):
        from mesh.data.grants import validate_issued_source
        require(run_object is not None, 'retained issue needs authenticated run')
        validate_issued_source(row, run_object)
    if key.startswith('native-faa-preparation/'):
        from mesh.runtime import native_faa_round_staging as staging
        from mesh.control.native_faa_paging import productive_version
        ordinal = productive_version(run_object, S.FAA_RECORD_V2.decode(row['record'])['version'])
        require(run_object is not None and partition == '0' and key == staging.key(row['name'], ordinal),
                'native FAA preparation outside services/0')
        operation = 'op/'+T.q_key('native-faa-round-stage', row['name'], ordinal)
        originals = [r['row'] for r in source_rows or () if (r['domain'],r['partition'],r['k']) ==
                     ('services','0',operation)]
        require(len(originals) == 1, 'native FAA preparation lacks its original stage receipt')
        staging.accepted(run_object, row, S.OPERATION_RECEIPT.decode(originals[0]))
        if control_key is not None:
            envelope.verify('faa-state', row['metadata'], control_key)
    if key.startswith(('native-faa-assignment/', 'native-faa-assignment-source/', 'native-faa-origin/')):
        from mesh.control.native_faa_seed import validate
        name = key.split('/')[1]
        require(partition == '0' and run_object.get('native_initialization', {}).get('v') == 3
                and name in validate(run_object)['states'], 'native FAA seed verifier source outside signed policy')
    if key.startswith('native-initial-parent/'):
        policy = (run_object or {}).get('native_initialization', {})
        require(policy.get('v') in (2, 3) and partition == '0' and row['block'] < len(policy['owners']),
            'native initial parent outside signed placement')
        owner = policy['owners'][row['block']]
        require((owner['block'], owner['participant_id'], owner['incarnation']) ==
            (row['block'], row['holder_pid'], row['holder_inc']), 'native initial parent differs from signed placement')
    if key.startswith('native-ready-group/'):
        require('native_ready_groups' in run_object and partition == '0'
                and key == S.rest('native-ready-group',row['group']), 'native READY group home or key differs')
    if key.startswith('terminal-work/'):
        require(source_rows is not None, 'terminal work needs its retained original issue')
        originals = [e for e in source_rows if (e['domain'], e['partition'], e['k']) ==
                     (domain, partition, 'issue/' + row['range_id'])]
        require(len(originals) == 1 and ids.cid(originals[0]['row']) == row['issued_range_cid'], 'terminal issue identity differs')
        from mesh.data.grants import validate_issued_source
        issue = S.ISSUED_RANGE_SOURCE.decode(originals[0]['row'])
        validate_issued_source(issue, run_object)
        require((row['participant_id'], row['incarnation']) == (issue['participant_id'], issue['incarnation']), 'terminal issue subject differs')
    if domain == 'services' and key.startswith('verification/'):
        from mesh.control.services import verifier as V
        policy = V.verification_policy(run_object)
        if 'policy_digest' in row:
            require(row['policy_digest'] == V.digest(policy), 'verification source policy differs')
        if 'verifier_pid' in row:
            require(row['verifier_pid'] in policy['trusted_verifiers'], 'verification worker is untrusted')
    if key.startswith('shard-clock/'):
        from mesh.control.services.shard_clock import COUNTS, _accounting
        sources = row['sources']
        total = row['totals'] if key.endswith('/pending') else row
        _accounting(total)
        require(sources and all(total[k] == sum(s[k] for s in sources) for k in COUNTS), 'clock source sum differs')
        for source in sources:
            _accounting(source)
            require(source['lineage_id'] == run_object['lineage_id'] and source['cluster_id'] > 0
                    and source['revision'] > 0, 'clock source context differs')
        expected = {('grants', '0')} if route_spec is None else {
            (r['domain'], r['partition']) for r in route_spec if r['domain'] == 'grants'}
        require({(s['domain'], s['partition']) for s in sources} == expected, 'clock source cover differs')
