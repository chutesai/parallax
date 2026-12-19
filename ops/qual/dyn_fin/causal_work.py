"""Independent CPU replay of original issued, completed, signed G work.

These are productive numerical facts, not probation, FAA mass, ownership or
departure authority. The ordinary consumers must still authorize each effect.
"""
import struct

from mesh.control import schema as S,txn as T
from mesh.data.grants import RANGE,DataAuthority,validate_issued_source
from mesh.data.tiles import CorpusManifest
from mesh.data.fleet_stream import TokenBatch
from mesh.discovery.source_schemas import validate_source_row
from mesh.participant.backends.cpu import CpuEmbedding,_bytes
from mesh.runtime.committed_reads import require
from mesh.wire import cbor,envelope,ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_receipt import committed_receipt_bytes, verify_receipt_effects


def work_manifest(run, fetch, control_key):
    manifest = CorpusManifest(fetch(run['corpus_manifest_cid']), control_key)
    require(manifest.cid == run['corpus_manifest_cid'] and S.binding_of(manifest.body) == S.binding_of(run),
        D.WRONG_RUN)
    tiles = manifest.body['tiles']
    require(len(tiles) == 1 and tiles[0]['part_tokens'] == [8], D.REFUSED_BINDING,
        'CPU qualification requires its sealed eight-token corpus tile')
    return manifest


def issued_tile(manifest, grant):
    """Resolve the original absolute visit before loading its reusable tile bytes."""
    interval = grant['visit_interval']
    start, end = interval.get('tile_start'), interval.get('tile_end')
    require(type(start) is int and type(end) is int and end == start + 1, D.REFUSED_BINDING,
        'CPU work requires one issued tile visit')
    parts = manifest.parts(interval)
    require(len(parts) == grant['part_count'] == 1 and parts[0]['tokens'] == grant['token_count'] == 8
        and parts[0]['tile_part'] == 0 and ids.cid(cbor.encode(parts)) == grant['tile_parts_cid'],
        D.REFUSED_DIGEST, 'issued tile parts differ from the signed corpus visit')
    # G starts the CPU shard at visit zero and advances served by one whole
    # tile per Issue. The original reply retains that cumulative token count.
    require(grant['issued_clock'] == end * grant['token_count'], D.REFUSED_RECEIPT,
        'issued token clock differs from the absolute corpus visit')
    return manifest.tile(parts[0]['tile_index'])


def original_issue(run, rows, fetch, partition, grant):
    """Bind the retained original range to its T29 allocation and CPU budget charge."""
    pid, inc, seq, rid = (grant[k] for k in ('participant_id', 'incarnation', 'request_seq', 'range_id'))
    binding = S.binding_of(run)
    request = dict(participant_id=pid, incarnation=inc, request_seq=seq)
    require(rid == T.payload_hash(dict(request, **binding)).hex()[:32] and grant['state'] == 'OUTSTANDING'
        and grant['remaining_tokens'] == grant['token_count'], D.REFUSED_RECEIPT)
    q = T.q_key('issue', pid, inc, seq)
    digest = T.payload_hash(request)
    effects = {'range/'+rid, 'cursor-part', 'counters', S.rest('req', pid, inc, seq),
        S.rest('request-index', pid, inc), S.rest('grant-index', pid), S.rest('grant-index', pid, inc),
        S.rest('replay', 'index', DataAuthority.scope(pid, inc)), S.rest('cpu-budget', pid, inc)}
    archived = rows.get(('grants', partition, 'issue/'+rid))
    if archived is not None:
        value = S.ISSUED_RANGE_SOURCE.decode(archived)
        validate_issued_source(value, run)
        require(S.binding_of(value) == binding and value['grant_bytes'] == RANGE.encode(grant), D.REFUSED_RECEIPT)
        receipt = fetch(value['receipt_cid'])
        require(ids.cid(receipt) == value['receipt_cid'], D.REFUSED_DIGEST)
        verify_receipt_effects(receipt, binding, q, digest, effects, 'T29')
        return
    receipt = committed_receipt_bytes(rows, 'grants', partition, q, 'T29')
    verify_receipt_effects(receipt, binding, q, digest, effects, 'T29')
    matches = []
    for (domain,home,key),raw in rows.items():
        if (domain,home) != ('grants',partition) or not key.startswith(('request-index/','replay/grant-results/')):continue
        value = cbor.decode(raw)
        entries = value.get('replies',[]) if key.startswith('request-index/') else [value]
        for entry in entries:
            if entry.get('range',{}).get('range_id') != rid:continue
            expected = (S.rest('request-index',pid,inc) if key.startswith('request-index/') else
                S.rest('replay','grant-results',DataAuthority.scope(pid,inc),seq))
            require(key == expected and set(entry) == {'request_seq','range','body'}
                and entry['request_seq'] == seq and entry['range'] == grant
                and entry['body'] == dict(v=1,range_id=rid,served=grant['issued_clock'],issued_clock=grant['issued_clock'],
                    clock_seq=grant['clock_seq'],aggregate_seq=grant['clock_seq'],shard=0),D.REFUSED_RECEIPT)
            matches.append(entry)
    require(len(matches) == 1,D.REFUSED_RECEIPT,'missing or ambiguous original G issue')


def verify_reservation(run, rows, subject, count):
    """Each eight-token Issue increments this subject's lifetime budget term once."""
    pid = subject['participant_id']
    key = S.rest('cpu-budget', pid, 1)
    matches = [raw for (domain, _, name), raw in rows.items() if (domain, name) == ('grants', key)]
    require(len(matches) == 1, D.REFUSED_RECEIPT, 'missing or ambiguous CPU lifetime reservation')
    budget = S.CPU_EXECUTION_BUDGET.decode(matches[0])
    require(S.binding_of(budget) == S.binding_of(run) and
        (budget['participant_id'], budget['incarnation'], budget['measurement_digest'],
         budget['term'], budget['issued_tokens']) == (pid, 1, ids.sha256(subject['measurement']), count, 8 * count),
        D.REFUSED_RECEIPT, 'CPU lifetime reservation differs from the original grants')


def original_completion(rows, partition, work):
    """Replay the one-part T30 body and its terminal accounting writes."""
    pid, inc, rid = (work[k] for k in ('participant_id', 'incarnation', 'range_id'))
    body = dict(range_id=rid, part=0, tokens=work['input_tokens'])
    body.update(payload_hash=T.payload_hash(body), cpu_work=work['report'])
    q = T.q_key('complete', rid, 0)
    raw = committed_receipt_bytes(rows, 'grants', partition, q, 'T30')
    effects = {'range/'+rid, 'counters', 'cpu-work/'+rid, 'cpu-work-observation/'+rid,
        S.rest('part', rid, 0), S.rest('cpu-progress', pid, inc), S.rest('grant-index', pid),
        S.rest('grant-index', pid, inc), S.rest('replay', 'index', DataAuthority.scope(pid, inc))}
    verify_receipt_effects(raw, S.binding_of(work), q, T.payload_hash(body), effects, 'T30')
    return raw


def completed_work_history(rows, *, participant_id=None):
    """Read original work and its T30 decision at each committed grant key."""
    history = {}
    for key, raw in rows.items():
        domain, partition, name = key
        if domain != 'grants' or not name.startswith('cpu-work/'):
            continue
        work = S.CPU_WORK_RESULT.decode(raw)
        if participant_id is None or work['participant_id'] == participant_id:
            history[key] = (raw, original_completion(rows, partition, work))
    return history


def verify(cut,pid):
    from ops.qual.dyn_fin.causal import CheckedCut
    require(type(cut) is CheckedCut,D.REFUSED_AUTH)
    return replay_work(cut.run, cut.rows, cut.blob, cut.control_pubkey, pid)


def replay_work(run, rows, fetch, control_key, pid):
    """Derive numerical history from the certified run and its signed snapshot."""
    subject = next((s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid),None)
    require(subject is not None,D.REFUSED_AUTH)
    measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'],subject['node_pubkey']).body_bytes)
    require(S.binding_of(measurement) == S.binding_of(run) and
        (measurement['participant_id'],measurement['incarnation'],measurement['recipe_cid']) ==
        (pid,1,run['model']['recipe_cid']),D.REFUSED_BINDING)
    combined = cbor.sorted_iarray([dict(domain=d,partition=p,k=k,row=raw)
        for (d,p,k),raw in rows.items()],('domain','partition','k'))
    work = []
    for row in combined:
        if row['domain'] != 'grants' or not row['k'].startswith('cpu-work/'):continue
        result = S.CPU_WORK_RESULT.decode(row['row'])
        if result['participant_id'] == pid:work.append((result['capture_seq'],row,result))
    work.sort(key=lambda item:item[0])
    recipe_raw = fetch(run['model']['recipe_cid'])
    recipe = S.validate_cpu_recipe(S.CPU_RECIPES.decode(recipe_raw), run_object=run)
    steps = recipe['steps']
    require([seq for seq, _, _ in work] == list(range(1, steps+1)), D.REFUSED_RECEIPT,
        f'all {steps} original G results required')
    verify_reservation(run, rows, subject, len(work))
    reports = [S.validate_cpu_work_report(run,S.CPU_WORK_REPORTS.decode(envelope.verify('cpu-work-report',
        result['report'],subject['node_pubkey']).body_bytes)) for _,_,result in work]
    auxiliary = run.get('cpu_lifecycle', {}).get('v') == 2
    if auxiliary:
        versions = [3, 3, 3, 4][:steps]
    else:
        versions = [2]*steps
    require([report['v'] for report in reports] == versions, D.REFUSED_BINDING)
    canonical = CpuEmbedding(run,recipe_raw=recipe_raw)
    if auxiliary:
        from mesh.runtime import cpu_lifecycle as L,indexer_faa,router_faa
        from mesh.runtime.cpu_faa_capture import CpuFaaCapture
        states = {name:kernel.decode_state(L.faa_seed(run,name,fetch))
            for name,kernel in (('indexer',indexer_faa),('router',router_faa))}
        canonical.faa_capture = CpuFaaCapture(canonical,states)
    # The RunObject key was independently verified by SignedCutOracle. The
    # manifest must use that same certified key, never one named by a report.
    manifest = work_manifest(run, fetch, control_key)
    initial = _bytes(canonical.model.weight)
    receipts = []
    ranges = []
    for (seq,row,result),report in zip(work,reports,strict=True):
        validate_source_row(row,run_object=run,source_rows=combined)
        grant = RANGE.decode(result['grant_bytes'])
        require((grant['participant_id'],grant['incarnation'],grant['range_id']) == (pid,1,result['range_id']),D.REFUSED_BINDING)
        original_issue(run, rows, fetch, row['partition'], grant)
        raw_observation = rows.get(('grants', row['partition'], 'cpu-work-observation/'+result['range_id']))
        require(type(raw_observation) is bytes, D.REFUSED_RECEIPT, 'causal source row absent')
        observation = S.CPU_WORK_OBSERVATION.decode(raw_observation)
        validate_source_row(dict(domain='grants',partition=row['partition'],
            k='cpu-work-observation/'+result['range_id'],row=S.CPU_WORK_OBSERVATION.encode(observation)),
            run_object=run,source_rows=combined)
        require(measurement['not_before_unix_ms'] <= observation['completed_unix_ms']
            < report['original_deadline_unix_ms'] <= measurement['expiry_unix_ms'],D.REFUSED_DEADLINE)
        tile = issued_tile(manifest, grant)
        raw = fetch(tile['cid'])
        require(len(raw) == 32,D.REFUSED_DIGEST)
        tokens = struct.unpack('<8I',raw)
        batch = TokenBatch(1,raw,struct.pack('<8I',*(tokens[1:]+(0,))),bytes([1]*7+[0]),
            1,8,8,7,8,((grant['range_id'],0,8,1),),'o200k-d1',201216)
        before = canonical.work_digest()
        measured = canonical.step(batch)
        after = canonical.work_digest()
        require((report['before_digest'],report['after_digest'],report['loss'],report['input_tokens'],report['productive_tokens']) ==
            (before,after,cbor.f64be(measured.loss),measured.input_tokens,measured.actual_tokens),D.REFUSED_DIGEST,
            'independent full CPU replay differs from original G work')
        if auxiliary:
            require(report['faa_step'] == canonical.faa_capture.rows[-1],D.REFUSED_DIGEST)
        receipts.append(ids.cid(original_completion(rows, row['partition'], result)))
        ranges.append(grant['range_id'])
    raw_progress = rows.get(('grants', work[-1][1]['partition'], S.rest('cpu-progress', pid, 1)))
    require(type(raw_progress) is bytes, D.REFUSED_RECEIPT, 'causal source row absent')
    progress = S.CPU_WORK_PROGRESS.decode(raw_progress)
    require((progress['participant_id'],progress['incarnation'],progress['capture_seq'],progress['range_id'],
        progress['state_digest'],progress['input_tokens'],progress['productive_unmasked_tokens']) ==
        (pid,1,steps,ranges[-1],after,8*steps,7*steps) and len(set(ranges)) == len(set(receipts)) == steps,D.REFUSED_RECEIPT)
    final = _bytes(canonical.model.weight)
    require(initial != final,D.REFUSED_STATE)
    return dict(participant_id=pid,incarnation=1,steps=steps,input_tokens=8*steps,productive_unmasked_tokens=7*steps,
        numerical_digest=after,range_ids=ranges,completion_cids=receipts,
        before_parameters=initial,after_parameters=final,auxiliary_work=auxiliary)
