"""Link numerical expiry to actual original refusal and new native health.

This is one stopped-control premise. Kernel stop continuity, the original
supervisor watchdog decision and owned rank reaping remain separate. A lease
revocation or unsigned result file cannot supply numerical-expiry evidence.
"""
from dataclasses import dataclass
import time

from mesh.control import members as M, schema as S
from mesh.runtime.committed_reads import require
from mesh.wire import envelope
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_collect import check_observed_successor
from ops.qual.dyn_fin.causal_heartbeat_wire import ObservedLiveHeartbeatRefusal
from ops.qual.dyn_fin.causal_liveness import ObservedLiveness


@dataclass(frozen=True, init=False)
class ObservedRankExpiry:
    earlier: ObservedLiveness
    refusal: ObservedLiveHeartbeatRefusal
    original_rank_deadline_unix_ms: int
    session_present: bool
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use numerical_expiry')


def check_expiry_cut(run, previous, started, progress_head_ms, heartbeat, head, policy, rows):
    """Derive numerical expiry and non-renewal from the two signed snapshots."""
    timing = run['timing']
    require(type(started) is int and started > 0 and previous['incarnation'] == 1
        and len(previous['rank_progress_at']) == 1, D.REFUSED_RECEIPT)
    cutoff = max(previous['rank_progress_at'][0], started) + timing['T_rank']
    require(started <= progress_head_ms <= cutoff, D.REFUSED_DEADLINE,
        'donor progress head must be within the original numerical cutoff')
    require(heartbeat['sequence'] > previous['heartbeat_seq']
        and tuple(heartbeat['rank_progress']) == tuple(previous['rank_progress']), D.REFUSED_BINDING)
    require(heartbeat['time_unix_ms'] <= cutoff < head['time_unix_ms']
        and policy['run_status'] == 'TRAINING' and policy['training_started_unix_ms'] == started,
        D.REFUSED_DEADLINE, 'health head must follow the original numerical cutoff')
    raw = rows.get(('members', '0', 'sess/'+heartbeat['participant_id']))
    if raw is None:
        return False
    session = M.SESSION_RECORD.decode(raw)
    require(session['incarnation'] == 1
        and previous['heartbeat_seq'] <= session['heartbeat_seq'] < heartbeat['sequence']
        and all(session[field] == previous[field] for field in
            ('rank_progress', 'rank_baseline', 'rank_progress_at', 'training_entitled'))
        and session['progress_observed_at'] <= cutoff
        and session['fresh_until'] <= cutoff + timing['session_ttl'], D.REFUSED_RECEIPT,
        'the failed request or a post-cutoff R1 was renewed')
    return True


def numerical_expiry(earlier, refusal):
    """Consume same-process signed/IO observations without backdating a read."""
    require(type(earlier) is ObservedLiveness and type(refusal) is ObservedLiveHeartbeatRefusal,
        D.REFUSED_AUTH)
    attempt, health = refusal.attempt, refusal.health
    wire, body = attempt.wire, attempt.body
    run = earlier.checked.run
    require(earlier.checked.run_env == attempt.run_env == health.checked.run_env
        and run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
        and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2, D.WRONG_RUN)
    require(body['participant_id'] == earlier.participant_id and body['incarnation'] == 1
        and body['sequence'] > earlier.heartbeat_sequence
        and body['rank_progress'] == earlier.rank_progress, D.REFUSED_BINDING)
    # Actual missing-session/auth refusals are valid negative IO facts, but
    # they do not demonstrate the original numerical timeout. Also exclude
    # stale-report expiry through the original freshness proof in live_refusal.
    require(wire.outcome_kind == 'reply' and wire.status == D.REFUSED_DEADLINE, D.REFUSED_STATE)
    cutoff = earlier.original_rank_deadline_unix_ms
    require(cutoff == max(earlier.rank_progress_at[0], earlier.training_started_unix_ms)
        + run['timing']['T_rank'], D.REFUSED_DEADLINE)
    require(earlier.observed_ns <= wire.started_ns <= wire.finished_ns <= wire.deadline_ns
        and wire.started_unix_ms <= cutoff < wire.finished_unix_ms
        and body['time_unix_ms'] <= cutoff, D.REFUSED_DEADLINE)
    # This actual paired wall/monotonic sample is captured by the independent
    # original observer, never supplied by a serialized artifact. A wall-clock
    # jump alone cannot substitute for the remaining real monotonic interval.
    require(wire.finished_ns-earlier.observed_ns >=
        max(0, cutoff*1_000_000-earlier.observed_unix_ns), D.REFUSED_DEADLINE)
    require(health.started_ns >= wire.finished_ns and health.observed_ns <= refusal.observed_ns
        and health.endpoint == wire.endpoint, D.REFUSED_BINDING)
    head = check_observed_successor(earlier.checked, health.checked)
    policy = S.POLICY_COPIES.decode(health.checked.blob(head['policy_cid']))
    previous = M.SESSION_RECORD.decode(earlier.checked.row('members', '0', 'sess/'+earlier.participant_id,
        M.SESSION_RECORD))
    first = S.CONTROL_HEAD.decode(envelope.open_envelope(earlier.checked.head_env)['body'])
    present = check_expiry_cut(run, previous, earlier.training_started_unix_ms, first['time_unix_ms'],
        body, head, policy, health.checked.rows)
    observed = object.__new__(ObservedRankExpiry)
    for key, value in dict(earlier=earlier, refusal=refusal,
            original_rank_deadline_unix_ms=cutoff, session_present=present,
            observed_ns=time.monotonic_ns()).items():
        object.__setattr__(observed, key, value)
    return observed
