"""Bounded transport fault for an ORIGINAL stopped-rank heartbeat attempt.

The signed R1/session observation selects the numerical cutoff. This fault
delays only an already invoked original client call and spends its existing
attempt budget. It cannot send/re-sign/retry a heartbeat or extend a timeout.
Actuation alone supplies no expiry, refusal, no-renewal or control verdict.
"""
from dataclasses import dataclass
import threading
import time

from mesh.control import schema as S
from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import envelope
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_collect import _before
from ops.qual.dyn_fin.causal_liveness import ObservedLiveness


def remaining_after_delay(until_ns, *, deadline_ns, cancel=None):
    """Wait inside one delegated attempt; return ONLY its remaining budget."""
    require(type(until_ns) is type(deadline_ns) is int, D.RECORD_REJECTED)
    while True:
        now = time.monotonic_ns()
        require(not (cancel is not None and cancel.is_set()), D.RETRY_UNAVAILABLE)
        require(now < deadline_ns, D.REFUSED_DEADLINE)
        if now >= until_ns:
            return (deadline_ns-now)/1e9
        wait = min(until_ns-now, deadline_ns-now)/1e9
        if cancel is None: time.sleep(wait)
        else: cancel.wait(wait)


@dataclass(frozen=True, init=False)
class ObservedHeartbeatDelay:
    heartbeat: bytes
    rpc_auth: bytes
    original_rank_deadline_unix_ms: int
    started_ns: int
    until_ns: int
    deadline_ns: int
    finished_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use HeartbeatExpiryDelay.before_wire')


class HeartbeatExpiryDelay:
    """One transport actuation linked to this owner's actual R1 observation."""
    def __init__(self, observer):
        from ops.qual.dyn_fin.causal_heartbeat_wire import HeartbeatWireObserver
        require(type(observer) is HeartbeatWireObserver and not observer.closed
            and observer.sink is not None and observer.expiry_delay is None, D.REFUSED_AUTH)
        self.observer = observer
        self.reference = self.selected = self.observed = None
        self._latest_reference = None
        self._lock = threading.Lock()
        observer.expiry_delay = self

    def arm(self, observed, *, deadline=None, cancel=None):
        from mesh.runtime.committed_reads import ReadBudget as ArmBudget
        end = time.monotonic()+self.observer.oracle.run['limits']['rpc_query_deadline_ms']/1000
        budget = ArmBudget(end if deadline is None else min(end, deadline), cancel)
        budget.check()
        require(type(observed) is ObservedLiveness
            and observed.checked.run_env == self.observer.oracle.run_env
            and observed.participant_id == self.observer.pid, D.REFUSED_AUTH)
        head = S.CONTROL_HEAD.decode(envelope.open_envelope(observed.checked.head_env)['body'])
        policy = S.POLICY_COPIES.decode(observed.checked.blob(head['policy_cid']))
        require(policy['run_status'] == 'TRAINING'
            and policy['training_started_unix_ms'] == observed.training_started_unix_ms, D.REFUSED_STATE)
        # Only the ORIGINAL supervisor's successful wire can be this
        # observation's R1 acknowledgment. A supplied file/flag cannot arm it.
        matches = [wire for wire in self.observer.attempts
            if wire.heartbeat == observed.heartbeat and wire.outcome_kind == 'reply'
            and wire.reply.ok]
        require(bool(matches), D.REFUSED_RECEIPT)
        attempt = self.observer.verify(matches[-1])
        require(attempt.body['sequence'] == observed.heartbeat_sequence
            and attempt.body['rank_progress'] == observed.rank_progress, D.REFUSED_RECEIPT)
        with budget.locked(self._lock):
            if self._latest_reference is not None:
                previous = self._latest_reference
                _before(previous.checked, observed.checked)
                require(previous.observed_ns <= observed.observed_ns
                    and previous.heartbeat_sequence <= observed.heartbeat_sequence
                    and (previous.rank_progress, previous.rank_baseline, previous.rank_progress_at,
                        previous.training_started_unix_ms, previous.original_rank_deadline_unix_ms) ==
                    (observed.rank_progress, observed.rank_baseline, observed.rank_progress_at,
                        observed.training_started_unix_ms, observed.original_rank_deadline_unix_ms),
                    D.REFUSED_RECEIPT, 'stopped numerical deadline changed before transport actuation')
            budget.check()
            self._latest_reference = observed
            # Capture continues while the selected original wire is delayed.
            # Keep checking every later observation against the latest one,
            # but retain the exact premise selected BEFORE that original IO.
            # Replacing it can put reference.observed_ns after wire.started_ns
            # and destroy the unchanged numerical_expiry ordering proof.
            if self.selected is None:
                self.reference = observed

    def before_wire(self, auth, raw, *, deadline_ns, cancel=None):
        """Select at most one genuine new request; abstain if it cannot fit."""
        budget = ReadBudget(deadline_ns/1e9, cancel)
        budget.check()
        body, _ = self.observer._verify_signed(auth, raw)
        # Selection and completed-actuation publication spend the SAME
        # original attempt, including cancellation while awaiting the mutex.
        with budget.locked(self._lock):
            reference = self.reference
            if reference is None or self.selected is not None:
                return remaining_after_delay(0, deadline_ns=deadline_ns, cancel=cancel)
            now, unix = time.monotonic_ns(), time.time_ns()//1_000_000
            cutoff = reference.original_rank_deadline_unix_ms
            until = now+(cutoff+1-unix)*1_000_000
            timing = self.observer.oracle.run['timing']
            eligible = (body['sequence'] > reference.heartbeat_sequence
                and tuple(body['rank_progress']) == reference.rank_progress
                and body['time_unix_ms'] <= cutoff
                and -timing['max_skew'] <= cutoff+1-body['time_unix_ms'] <=
                    timing['T_hb_max']+timing['max_skew']
                and now < until and until+250_000_000 < deadline_ns)
            if not eligible:
                return remaining_after_delay(0, deadline_ns=deadline_ns, cancel=cancel)
            # Reservation coalesces competing original attempts. It is NOT
            # a completed delay: cancellation/deadline must leave observed
            # absent, and never supply actuation credit from selection alone.
            self.selected = (auth, raw, cutoff, now, until, deadline_ns)
        remaining_after_delay(until, deadline_ns=deadline_ns, cancel=cancel)
        observed = object.__new__(ObservedHeartbeatDelay)
        for key, value in dict(heartbeat=raw, rpc_auth=auth,
                original_rank_deadline_unix_ms=cutoff, started_ns=now,
                until_ns=until, deadline_ns=deadline_ns, finished_ns=time.monotonic_ns()).items():
            object.__setattr__(observed, key, value)
        with budget.locked(self._lock): self.observed = observed
        # Account for bookkeeping too; never restore the pre-wait timeout.
        return remaining_after_delay(0, deadline_ns=deadline_ns, cancel=cancel)
