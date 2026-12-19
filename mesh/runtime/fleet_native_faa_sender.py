"""Advance N on its own safe-point turn after the subject's original G has committed."""
import time

from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_native_faa_packet_store import read
from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
from mesh.runtime.fleet_native_training_receipt import verify_local
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


def next_update(sender, journal, budget):
    fleet = sender.fleet
    require(type(journal) is NativeNumericalJournal and journal.client is fleet.client, D.REFUSED_BINDING)
    with budget.locked(journal.journal.lock), _bounded_statements(
            journal.journal.db, budget.deadline, budget.cancel, check_source=journal._check) as execute:
        tables = {r[0] for r in execute("SELECT name FROM sqlite_master WHERE type='table' AND "
                                        "name IN ('native_replay_sender','native_faa_update_sources')")}
        if 'native_replay_sender' not in tables:
            return None
        for row in execute("SELECT s.seq,s.original,s.peer,s.assignment,s.stage,s.receipt,n.original,n.result,n.phase "
                           "FROM native_replay_sender s LEFT JOIN native_numerical_observation n ON s.seq=n.seq "
                           "WHERE s.stage='confirmed' ORDER BY s.seq"):
            budget.check()
            seq, original, _, _, _, receipt, before, result, phase = row
            require(phase == 'INPUT_VERIFIED', D.UNKNOWN_COMMIT)
            evidence = ids.sha256(cbor.encode([original, receipt, before, result]))
            if seq in sender.faa_checked:
                require(sender.faa_checked[seq] == evidence, D.PAYLOAD_FORK)
                continue
            measured = cbor.decode(result)
            if not measured['optimizer_committed']:
                continue
            before, original, effect = cbor.decode(before), cbor.decode(original), cbor.decode(receipt)
            verify_local(effect, fleet.run, fleet.client.context['participant_id'], fleet.client.context['incarnation'],
                         seq, original, before['before'], measured)
            job = ids.cid(original['job'])
            saved = ('native_faa_update_sources' in tables and execute(
                'SELECT root FROM native_faa_update_sources WHERE job=?', (job,)).fetchone())
            return seq, job, row[1:6], cbor.from_f64be(before['deadline']), bool(saved), evidence
    return None


def poll(sender, journal):
    fleet = sender.fleet
    cancel = fleet.client.endpoint.cancel
    budget = ReadBudget(time.monotonic() + fleet.run['limits']['rpc_query_deadline_ms']/1000, cancel)
    item = next_update(sender, journal, budget)
    if item is None:
        return False
    seq, job, saved, end, complete, evidence = item
    from mesh.control.native_faa_paging import checkpoint_samples
    if complete:
        # Re-read the physical pages on restart. This read grants no new
        # mutation lifetime and cannot preempt E's independent receipt.
        from mesh.runtime.fleet_native_faa_packet_store import read_origins
        cached = sender.faa_certified.get(seq)
        if cached is None:
            read_origins(journal, job, budget)
            records = read(journal, job, fleet.run, budget, inventory=checkpoint_samples(fleet.run))
            if records is not None:
                budget = ReadBudget(min(budget.deadline, end), cancel)
                pairs = _certify(fleet, journal, seq, job, records, saved, budget)
                sender.faa_certified[seq] = evidence, pairs
                return True
        else:
            from mesh.runtime.fleet_native_faa_copies import advance
            require(cached[0] == evidence, D.PAYLOAD_FORK)
            if not advance(fleet, journal, job, cached[1], ReadBudget(end, cancel)):
                return True
            del sender.faa_certified[seq]
    else:
        from mesh.runtime.fleet_native_recompute_source import NativeReplayProducer
        from mesh.runtime.fleet_native_replay_inputs import reconstruct
        budget = ReadBudget(end, cancel)
        budget.check()
        try:
            candidate = sender.faa_candidate
            if candidate is None or ids.cid(candidate[0].original['job']) != job:
                producer = NativeReplayProducer(reconstruct(journal, seq, deadline=end))
                candidate = sender._recover(producer, saved)
            relay, peer = candidate
            require(cbor.encode(relay.original) == saved[0] and peer == saved[1] and relay.deadline == end,
                    D.PAYLOAD_FORK)
            relay.observed_faa_packets(peer=peer, retain=True)
        except DynError as exc:
            return sender._wait_read(exc, budget)
        if sender.faa_candidate is candidate:
            sender.faa_candidate = None
        if checkpoint_samples(fleet.run):
            return True  # Sign the durable pair on its own safe-point turn.
    sender.faa_checked[seq] = evidence
    return True


def _certify(fleet, journal, seq, job, records, saved, budget):
    from mesh.wire import envelope
    budget.check()
    signed_job = cbor.decode(saved[0])
    pub = envelope.open_envelope(signed_job['join_certificate'])['_body']['node_pubkey']
    pid, inc = fleet.client.context['participant_id'], fleet.client.context['incarnation']
    require(ids.participant_id(pub) == pid and ids.cid(signed_job['job']) == job, D.REFUSED_AUTH)
    request = dict(sequence=seq, job=job, packets={k:r['cid'] for k,r in records.items()})
    reply = fleet.client.request('NativeFaaWorkSign', request, deadline=budget.deadline)
    require(type(reply) is dict and reply.keys() == records.keys(), D.REFUSED_BINDING)
    for name, pair in reply.items():
        from mesh.runtime.native_faa_packet_pages import verify
        require(type(pair) is dict and set(pair) == {'work', 'metadata', 'index', 'dependencies'}, D.REFUSED_BINDING)
        work, meta, index = verify(fleet.run, pair['work'], pair['metadata'], pair['index'],
                                   pair['dependencies'], pub=pub)
        require(work['capture_seq'] == seq and work['participant_id'] == pid and work['incarnation'] == inc
                and meta['name'] == name and index['job'] == job and all(
                    index[k] == records[name][k] for k in ('cid', 'size', 'pages')), D.REFUSED_DIGEST)
    encoded = cbor.encode(reply)
    with budget.locked(journal.journal.lock), _bounded_statements(
            journal.journal.db, budget.deadline, budget.cancel, check_source=journal._check) as execute:
        execute('CREATE TABLE IF NOT EXISTS native_faa_signed_packets (job BLOB PRIMARY KEY, reply BLOB NOT NULL)')
        execute('INSERT OR IGNORE INTO native_faa_signed_packets VALUES (?,?)', (job, encoded))
        row = execute('SELECT reply FROM native_faa_signed_packets WHERE job=?', (job,)).fetchone()
        require(row == (encoded,), D.PAYLOAD_FORK)
    return reply
