"""Bind an effect's elected T-07 participant term to its original members cut."""
from mesh.control import liveness as L, members as M, schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_training_reads import read_rows
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def pin(store, tx, reads, cut, term, *, now_ms):
    pid, inc = cut.participant_id, cut.incarnation
    term_key = S.rest('pterm', pid)
    accepted = cut.record('members', term_key, M.PARTICIPANT_TERM)
    member = cut.current_participant(pid)
    previous, participant = accepted.value, member.value
    fields = ('participant_id', 'incarnation', 'participant_term', 'role', 'effect_scope', 'status',
              'source_generation', 'source_digest')
    require(term is not None and all(term[k] == previous[k] for k in fields) and
            (term['participant_id'], term['incarnation'], term['participant_term']) ==
            (pid, inc, participant['term']) and previous['source_digest'] == ids.sha256(member.raw),
            D.REFUSED_PREDECESSOR)
    revision = term['source_revision']
    if revision == previous['source_revision']:
        return

    # Members writes its term at a membership transition. T-07.F also writes
    # the destination term on R1 freshness import. Prove that distinct revision
    # from the very same physical subject rows that R1 used for read_sources.
    require(previous['source_revision'] < revision, D.REFUSED_PREDECESSOR)
    home = S.Partition(cut.binding['run_id'], 'members')
    pk, sk, lk, fk = L._subject_keys(pid, inc)
    source_key, cursor_key = S.rest('src', 'member', pid), S.rest('source', 'member', pid)
    session = cut.session(pid, inc)
    keys = [home.key(k) for k in (pk, sk, lk, fk, term_key)]
    keys.extend(tx.p.key(k) for k in (source_key, cursor_key))
    rows = read_rows(store, keys, revision=reads.revision, budget=cut.budget)
    part, sess, owner, fence, master, source_row, cursor_row = (rows[k] for k in keys)
    require(fence is None and all(r is not None for r in (part, sess, owner, master, source_row, cursor_row))
            and part.value == member.raw and master.value == accepted.raw, D.REFUSED_PREDECESSOR)
    live_rev = max(r.mod_revision for r in (part, sess, owner))
    sess_ahead = (
        revision < live_rev
        and sess.mod_revision == live_rev
        and max(part.mod_revision, owner.mod_revision) <= revision
    )
    require(revision == live_rev or sess_ahead, D.REFUSED_PREDECESSOR)
    current = M.SESSION_RECORD.decode(sess.value)
    if sess.value != session.raw:
        old = session.value
        require(
            current['participant_id'] == old['participant_id']
            and current['incarnation'] == old['incarnation']
            and current['lease_id'] == old['lease_id']
            and current['rank_baseline'] == old['rank_baseline']
            and current['heartbeat_seq'] >= old['heartbeat_seq']
            and current['fresh_until'] >= old['fresh_until']
            and current['training_entitled'] is True,
            D.REFUSED_PREDECESSOR,
        )
    source = M.SOURCE_MEMBER.decode(source_row.value)
    cursor = M.PROJECTION_CURSOR.decode(cursor_row.value)
    live = L.LIVENESS_OWNER.decode(owner.value)
    require(all(source[k] == term[k] for k in (*fields, 'source_revision')) and
            source['source_generation'] == participant['term'] and source['source_digest'] == ids.sha256(part.value)
            and (sess_ahead or source['session_digest'] == ids.sha256(sess.value)) and
            (cursor['source_lineage'], cursor['source_partition']) == (cut.binding['lineage_id'], '0') and
            cursor['floor_generation'] <= source['source_generation'] and
            all(cursor[k] == source[k] for k in ('source_digest', 'source_generation', 'source_revision',
                                                  'heartbeat_seq', 'fresh_until')), D.REFUSED_PREDECESSOR)
    # The liveness owner row records the transfer's baseline. The elected
    # R1 transaction advances the session and its authenticated delta together.
    require((live['participant_id'], live['incarnation'], live['owner_peer_id'], live['term']) ==
            (pid, inc, current['liveness_owner'], current['liveness_owner_term']) and
            live['lease_id'] == current['lease_id'] and live['heartbeat_seq'] <= current['heartbeat_seq'] and
            (
                (source['heartbeat_seq'] <= current['heartbeat_seq'] and source['fresh_until'] <= current['fresh_until'])
                if sess_ahead
                else all(source[k] == current[k] for k in ('heartbeat_seq', 'fresh_until'))
            ) and
            str(sess.lease) == current['lease_id'] and sess.lease > 0 and current['training_entitled']
            and current['fresh_until'] > now_ms and source['fresh_until'] > now_ms, D.REFUSED_AUTH)
    # Positive MOD guards all decoded bytes, including same-byte rewrites.
    original = T.Txn(home).absent(fk).lease(sk, sess.lease)
    for name, row in ((pk, part), (sk, sess), (lk, owner), (term_key, master)):
        original.mod(name, row.mod_revision)
    tx.compares.extend(original.compares)
    tx.mod(source_key, source_row.mod_revision).mod(cursor_key, cursor_row.mod_revision)
