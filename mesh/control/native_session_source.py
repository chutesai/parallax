"""Carry a measured native capability across an R1 session write in the same CAS."""
from mesh.control import members as M, schema as S
from mesh.wire import ids


def keys(run, pid):
    if S.is_native_owner_layout(run) and run['execution_profile'] == 'production':
        return (S.rest('owner-evidence', pid), S.rest('pterm', pid))
    return ()


def put_session(tx, reads, selection, session):
    pid = session['participant_id']
    sk = S.rest('sess', pid)
    raw = M.SESSION_RECORD.encode(session)
    tx.put(sk, raw, lease=int(session['lease_id']))
    names = keys(selection.ro, pid) if selection is not None else ()
    if not names:
        return
    evidence_key, term_key = names
    row = reads.get(evidence_key)
    tx.row(evidence_key, row)
    if row is None:
        return
    source = S.OWNER_CAPABILITY_SOURCE.decode(row.value)
    part = reads.decoded(S.rest('part', pid), M.PARTICIPANT_RECORD)
    term = reads.decoded(term_key, M.PARTICIPANT_TERM)
    # R1 already guards the exact live member, prior session and lease,
    # policy and fence. Carry only the matching predecessor. An unrelated
    # or already stale measurement remains unavailable to the class reader.
    if (term is None or
            (term['participant_id'], term['incarnation'], term['status']) != (pid, session['incarnation'], 'live') or
            S.binding_of(source) != S.binding_of(selection.ro) or
            source['capability_limits_cid'] != selection.ro['capability_limits'] or
            source['run_object_cid'] != ids.cid(selection.env) or
            (source['participant_id'], source['incarnation'], source['participant_term']) !=
            (pid, term['incarnation'], term['participant_term']) or
            source['participant_term'] != part['term'] or source['source_generation'] != term['source_generation'] or
            not term['source_revision'] <= source['source_revision'] <= reads.revision or
            source['member_digest'] != ids.sha256(reads.get(S.rest('part', pid)).value) or
            source['session_digest'] != ids.sha256(reads.get(sk).value) or source['fence_digest'] != bytes(32)):
        return
    updated = dict(source, policy_cid=ids.cid(reads.get('policy').value),
                   source_revision=reads.revision, session_digest=ids.sha256(raw))
    tx.row(term_key, reads.get(term_key)).put(evidence_key, S.OWNER_CAPABILITY_SOURCE.encode(updated))
