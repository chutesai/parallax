"""Crash recovery for a rank's original grant dispatch on the same boot."""
from contextlib import contextmanager
import logging
import os
import sqlite3
import threading
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_state_transfer import _bounded_statements
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)
_PRUNE_LOGGED = False
_WAL_WRITE_COUNT = 0
_WAL_CHECKPOINT_EVERY = 16
_WAL_JOURNAL_SIZE_LIMIT = 2 << 20


def _grant_dispatch_prune_enabled() -> bool:
    """Kill switch for pruning expired native trainer_cpu_dispatch rows (default ON)."""
    global _PRUNE_LOGGED
    raw = os.environ.get("MESH_GRANT_DISPATCH_PRUNE", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _PRUNE_LOGGED:
        _PRUNE_LOGGED = True
        log.info("GRANT_DISPATCH_PRUNE enabled=%d env=%r", int(enabled), raw)
    return enabled


def _previous_outcome(row, raw, end):
    if row is None:
        return None
    if len(row) >= 5:
        original_raw, original_end, refusal, auth, refusal_reason = row[:5]
    else:
        original_raw, original_end, refusal, auth = row
        refusal_reason = None
    require(original_raw == raw, D.PAYLOAD_FORK)
    if original_end == end and refusal is not None:
        out = dict(status=refusal, body={})
        if refusal_reason is not None and int(refusal_reason):
            out['refusal_reason'] = int(refusal_reason)
        return out
    if original_end > end or (refusal is None and (auth is not None or original_end != end)):
        # Only G can settle a possibly sent request or a disputed allocation.
        return dict(receipt_only=True)
    return None


def _ensure_refusal_reason_column(execute) -> bool:
    try:
        cols = {row[1] for row in execute('PRAGMA table_info(trainer_cpu_dispatch)').fetchall()}
        if 'refusal_reason' in cols:
            return True
        execute('ALTER TABLE trainer_cpu_dispatch ADD COLUMN refusal_reason INTEGER')
        return True
    except sqlite3.Error:
        return False


def dispatch(service, ticket, *, deadline, cancel):
    """Claim before forwarding. A competing or restarted rank only reads a claimed effect."""
    require(service.cpu_issued_ranges is not None and not service.learner.closed, D.REFUSED_POLICY)
    require(type(ticket) is dict and set(ticket) == {'method', 'raw', 'end_ns', 'boot'}
            and ticket['method'] in ('Issue', 'Complete') and type(ticket['raw']) is bytes
            and 0 < len(ticket['raw']) <= S.CONTROL_BYTES and type(ticket['end_ns']) is int
            and type(ticket['boot']) is bytes, D.REFUSED_BINDING)
    method, raw, end = ticket['method'], ticket['raw'], ticket['end_ns']
    journal = service.fleet.journal
    require(journal.same_boot and ticket['boot'] == journal._boot_identity(), D.UNKNOWN_COMMIT)
    # Journal contention must leave room to report a refusal to this MAC caller.
    start = time.monotonic()
    budget = ReadBudget(start + .9*(deadline-start), cancel)
    body = cbor.decode(raw)
    run = service.learner.run_object
    native = 'native_input_completion' in run
    if native:
        from mesh.control.native_input_policy import validate
        from mesh.runtime.fleet_native_grant_reads import NativeIssuedRanges
        validate(run)
        require(type(service.cpu_issued_ranges) is NativeIssuedRanges, D.REFUSED_POLICY)
    if method == 'Issue':
        identity = service.cpu_issued_ranges._id(body)
    elif native:
        identity = service.cpu_issued_ranges.complete_identity(body)
    else:
        require(type(body) is dict and ids.is_hex32(body.get('range_id'))
                and type(body.get('part')) is int and body['part'] == 0, D.REFUSED_BINDING)
        identity = body['range_id']
    now = time.monotonic_ns()
    require(0 < end <= now + int(service._submit_budget_s * 1e9), D.REFUSED_DEADLINE)

    @contextmanager
    def journal_access(allocation):
        with service.fleet.live_journal(allocation), allocation.locked(journal.lock), _bounded_statements(
                journal.db, allocation.deadline, allocation.cancel) as execute:
            yield execute

    key = (method, identity)
    lookup_with_reason = ('SELECT raw, end_ns, refusal, auth, refusal_reason FROM trainer_cpu_dispatch '
                          'WHERE method=? AND identity=?')
    lookup_legacy = ('SELECT raw, end_ns, refusal, auth FROM trainer_cpu_dispatch '
                     'WHERE method=? AND identity=?')
    has_reason_col = False
    # At most one journal row per signed CPU grant and method. Keep the last
    # attempt after acknowledgement so a delayed original MAC cannot resend it.
    with journal_access(budget) as execute:
        is_dynamic_run = isinstance(run, dict) and bool(run.get('open_admission') or run.get('learner_tier'))
        has_reason_col = _ensure_refusal_reason_column(execute) if is_dynamic_run else False
        lookup = lookup_with_reason if has_reason_col else lookup_legacy
        # A committed refusal or referral to G needs only a reader. Any
        # decision to send or declare an unsent expiry still takes the
        # writer and checks the row again after concurrent claims settle.
        outcome = _previous_outcome(execute(lookup, key).fetchone(), raw, end)
        if outcome is not None:
            return outcome
        execute('BEGIN IMMEDIATE')
        try:
            row = execute(lookup, key).fetchone()
            outcome = _previous_outcome(row, raw, end)
            if outcome is not None:
                return outcome
            if time.monotonic_ns() >= end:
                return dict(expired=True)
            pruned = 0
            if row is None:
                if native:
                    # One original issue and all its sealed parts can require
                    # distinct retained claims. Bound each kind independently.
                    limit = run['replay_window_keys'] * (run['max_parts_per_range'] if method == 'Complete' else 1)
                    if _grant_dispatch_prune_enabled():
                        now_prune = time.monotonic_ns()
                        grace_ns = int(max(float(service._submit_budget_s) * 2.0, 300.0) * 1e9)
                        cur_p = execute(
                            'DELETE FROM trainer_cpu_dispatch WHERE method=? AND end_ns<=?',
                            (method, now_prune - grace_ns),
                        )
                        pruned += int(cur_p.rowcount or 0)
                    count, = execute('SELECT count(*) FROM trainer_cpu_dispatch WHERE method=?', (method,)).fetchone()
                    if count >= limit and _grant_dispatch_prune_enabled():
                        now_prune = time.monotonic_ns()
                        need = (count - limit) + 1 + max(1, limit // 8)
                        cur_e = execute(
                            'DELETE FROM trainer_cpu_dispatch WHERE rowid IN ('
                            'SELECT rowid FROM trainer_cpu_dispatch WHERE method=? AND end_ns<=? '
                            'ORDER BY end_ns ASC LIMIT ?)',
                            (method, now_prune, need),
                        )
                        pruned += int(cur_e.rowcount or 0)
                        count, = execute('SELECT count(*) FROM trainer_cpu_dispatch WHERE method=?', (method,)).fetchone()
                else:
                    limit = 2*S.cpu_qualification_steps(run)
                    count, = execute('SELECT count(*) FROM trainer_cpu_dispatch').fetchone()
                require(count < limit, D.REFUSED_LIMIT)
            if row is None or row[1] != end:
                if has_reason_col:
                    execute(
                        'INSERT OR REPLACE INTO trainer_cpu_dispatch '
                        '(method, identity, raw, end_ns, refusal, auth, refusal_reason) '
                        'VALUES (?,?,?,?,NULL,NULL,NULL)',
                        (*key, raw, end),
                    )
                else:
                    execute('INSERT OR REPLACE INTO trainer_cpu_dispatch VALUES (?,?,?,?,NULL,NULL)', (*key, raw, end))
            execute('COMMIT')
            if native and _grant_dispatch_prune_enabled():
                global _WAL_WRITE_COUNT
                _WAL_WRITE_COUNT += 1
                if pruned > 0 or (_WAL_WRITE_COUNT % _WAL_CHECKPOINT_EVERY) == 0:
                    try:
                        execute(f'PRAGMA journal_size_limit={_WAL_JOURNAL_SIZE_LIMIT}')
                        execute('PRAGMA wal_checkpoint(TRUNCATE)')
                    except sqlite3.Error:
                        pass
        finally:
            if journal.db.in_transaction:
                journal.db.execute('ROLLBACK')
    # Repeat the normal supervisor permission, signature, routing and receipt
    # handling. No recovery path may extend the rank's original allocation.
    send_end = min(deadline, end / 1e9)
    signed = None
    unresolved = 0
    refusals = set()
    lock = threading.Lock()

    def _matches_logical_raw(actual_raw: bytes) -> bool:
        if actual_raw == raw:
            return True
        from mesh.control import learner_tier as _LT
        if not _LT.is_enabled(run):
            return False
        try:
            decoded = cbor.decode(actual_raw)
        except Exception:
            return False
        if isinstance(decoded, dict) and isinstance(decoded.get('learner_proof'), bytes):
            stripped = {k: v for k, v in decoded.items() if k != 'learner_proof'}
            return cbor.encode(stripped) == raw
        return False

    def before_wire(actual_method, actual_raw, auth, attempt_end, attempt_cancel):
        nonlocal signed, unresolved
        require(actual_method == method and _matches_logical_raw(actual_raw), D.PAYLOAD_FORK)
        attempt = ReadBudget(min(send_end, attempt_end), attempt_cancel)
        with attempt.locked(lock):
            if signed is None:
                with journal_access(ReadBudget(min(budget.deadline, attempt.deadline), attempt_cancel)) as execute:
                    claimed = execute('UPDATE trainer_cpu_dispatch SET auth=? WHERE method=? AND identity=? '
                        'AND end_ns=? AND refusal IS NULL AND auth IS NULL', (auth, *key, end))
                    require(claimed.rowcount == 1, D.UNKNOWN_COMMIT)
                    signed = auth
            require(signed == auth, D.PAYLOAD_FORK)
            # A live worker can still prove it never called gRPC if its
            # attempt ended during the durable claim. Keep the conservative
            # claimed row if the process dies here instead.
            attempt.check()
            remaining = attempt.deadline - time.monotonic()
            require(remaining > 0, D.REFUSED_DEADLINE)
            unresolved += 1
            return remaining

    def after_reply(status):
        nonlocal unresolved
        # A missing or malformed reply never reaches this callback. A positive
        # can settle the grant only through the full result consumer.
        if status not in (D.OK, D.IDEMPOTENT_REPLAY, D.PENDING, D.UNKNOWN_COMMIT):
            with lock:
                unresolved -= 1
                refusals.add(status)

    with service.learner._wire.recording_grant_dispatch(before_wire, after_reply):
        try:
            result = service.request(method, body, deadline=send_end, cancel=cancel)
        except DynError as exc:
            if exc.status == D.UNKNOWN_COMMIT:
                raise
            result = dict(status=int(exc.status), body={})
            reason = int(getattr(exc, 'refusal_reason', 0))
            if reason:
                result['refusal_reason'] = reason
    if result['status'] == D.REFUSED_AUTH:
        # Sealed outage.relay_loss_wait_s only (nothing otherwise, nothing is sent here): the session
        # client opens a new session at its next heartbeat instead of renewing the refused one.
        from mesh.participant.learner_session import note_grant_refused
        note_grant_refused(service.learner)
    if result['status'] not in (D.OK, D.IDEMPOTENT_REPLAY, D.PENDING, D.UNKNOWN_COMMIT):
        # A local validation or disk failure after a positive/unknown send
        # cannot turn it into a definite rejection authorizing a new attempt.
        if unresolved or (refusals and result['status'] not in refusals):
            raise DynError(D.UNKNOWN_COMMIT)
        with journal_access(budget) as execute:
            reason_val = int(result.get('refusal_reason', 0) or 0) or None
            if has_reason_col:
                settled = execute(
                    'UPDATE trainer_cpu_dispatch SET refusal=?, refusal_reason=? '
                    'WHERE method=? AND identity=? AND end_ns=? AND auth IS ? AND refusal IS NULL',
                    (result['status'], reason_val, *key, end, signed),
                )
            else:
                settled = execute(
                    'UPDATE trainer_cpu_dispatch SET refusal=? WHERE method=? AND identity=? '
                    'AND end_ns=? AND auth IS ? AND refusal IS NULL',
                    (result['status'], *key, end, signed),
                )
            if not settled.rowcount:
                return dict(receipt_only=True)
    return result
