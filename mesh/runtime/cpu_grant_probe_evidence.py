"""Retain original CPU Issue wrappers before the normal trainer ACK drops them.

These bytes grant no work or departure credit. The independent keyless probe
must still replay the full original G3 source and observe a real RPC/native
reply. A resolved effect without its actual cached wrapper stays unavailable;
this producer never signs a replacement or changes any original RPC outcome.
"""
import logging
import sqlite3
import time

from mesh.control import schema as S
from mesh.identity.signing import _rpc_schema
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def retain(fleet, request, *, budget=None):
    run = fleet.learner.run_object
    if run.get('cpu_lifecycle') != L.POLICY:
        return  # Ordinary production and the original CPU seed recipe.
    L.work_policy(run)
    require(type(request) is dict and set(request) == {'participant_id', 'incarnation', 'request_seq'}
        and type(request['participant_id']) is str and type(request['incarnation']) is int
        and type(request['request_seq']) is int and 0 <= request['request_seq'] < 1 << 64
        and (request['participant_id'], request['incarnation']) == (fleet.learner.pid, fleet.learner.inc), D.REFUSED_BINDING)
    raw = cbor.encode(request)
    transport = fleet.learner._grant_transport
    if budget is None:
        budget = ReadBudget(time.monotonic() + run['limits']['rpc_query_deadline_ms'] / 1000)
    with budget.locked(transport._lock):
        pending = transport._pending.get(('Issue', raw))
        if pending is None:
            return  # Never invent an omitted/restarted transport observation.
        auth = bytes(pending.signed_rpc_auth)
        require(pending.protocol_version == 1 and pending.body == raw and 0 < len(auth) <= 4096,
            D.REFUSED_BINDING)
    body = envelope.verify('rpc-auth', auth, fleet.learner.identity.node_pubkey).body
    _rpc_schema(body)
    require(S.binding_of(body) == S.binding_of(run)
        and (body['participant_id'], body['incarnation'], body['method'], body['protocol_version']) ==
            (fleet.learner.pid, fleet.learner.inc, 'Issue', 1)
        and body['payload_digest'] == ids.sha256(raw)
        and body['package_digest'] in [p['digest'] for p in run['packages']], D.REFUSED_BINDING)
    try:
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        with fleet.live_journal(budget), budget.locked(fleet.journal.lock), _bounded_statements(
                fleet.journal.db, budget.deadline, budget.cancel) as execute:
            execute('CREATE TABLE IF NOT EXISTS trainer_cpu_grant_probe '
                '(request_seq TEXT PRIMARY KEY, request BLOB NOT NULL, auth BLOB NOT NULL)')
            # Lexical order preserves the entire original uint64 sequence.
            seq = f"{request['request_seq']:020d}"
            old = execute('SELECT request FROM trainer_cpu_grant_probe WHERE request_seq=?', (seq,)).fetchone()
            require(old is None or old == (raw,), D.PAYLOAD_FORK)
            if old is None:
                count, = execute('SELECT COUNT(*) FROM trainer_cpu_grant_probe').fetchone()
                require(count < S.cpu_qualification_steps(run), D.REFUSED_LIMIT)
            # Preserve the FIRST actual wrapper even if the same logical G
            # identity later has another legitimate transport replay envelope.
            execute('INSERT OR IGNORE INTO trainer_cpu_grant_probe VALUES (?,?,?)', (seq, raw, auth))
    except (OSError, sqlite3.Error):
        logging.getLogger(__name__).exception('CPU original Issue evidence retention failed')
