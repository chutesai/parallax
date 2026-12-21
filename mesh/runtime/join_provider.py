"""Rank-side L2 provider and K's handler for D's authenticated duplex channel.

D supplies a callable request(op, body)->dict scoped to this run/pid/incarnation.
This module defines the local operations; it does not open an unauthenticated
socket, ship a node key to ranks, or introduce new relay RPC selectors.
"""
import logging
import os
import sys
import time
from contextlib import ExitStack
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from mesh.control import schema as S,txn as T
from mesh.data.tiles import CorpusManifest
from mesh.data.trainer import GrantPreparationExpired, GrpcGrantTransport, Reply
from mesh.runtime.join_control_pack import require, blob
from mesh.runtime.join_rpc import GrantProxyChannel
from mesh.wire import cbor,envelope,ids
from mesh.wire.stability_switches import canon_sign_serialize_enabled, transient_refusal_retry_enabled
from mesh.wire.status import DynError, DynStatus as D, parse_status

_log = logging.getLogger(__name__)


_BASE_READ_TRANSIENTS = (
    D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
)
READ_TRANSIENTS = (
    D.HEAD_STALE, D.HEAD_BELOW_FLOOR, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
    D.RELAY_BUSY, D.RATE_LIMITED,
)


def _effective_read_transients():
    return READ_TRANSIENTS if transient_refusal_retry_enabled() else _BASE_READ_TRANSIENTS
_RANK_BRIDGE_RETRY_LIMIT_LOGGED = False

# Stop retrying pre-send rank-bridge REFUSED_LIMIT when less than this safety
# margin remains before the deadline. The supervisor receiver
# (rank_bridge.py:_serve) checks ``(deadline_ns - time.monotonic_ns()) > 0``
# after reading/decoding a frame and closes the entire duplex channel on
# REFUSED_DEADLINE. 250 ms absorbs local CBOR+HMAC encoding, Unix socketpair
# write, and receiver wake/decode tail latency under load; for short budgets
# (< 5 s), cap at 5% of the budget so short budgets keep retry room without
# sending a frame in the final instants.
RANK_BRIDGE_RETRY_DEADLINE_MARGIN_S = 0.25
RANK_BRIDGE_RETRY_DEADLINE_MARGIN_FRAC = 0.05


def _rank_bridge_retry_margin_s(budget_s: float) -> float:
    b = max(0.0, float(budget_s))
    if b <= 0.0:
        return 0.0
    return min(RANK_BRIDGE_RETRY_DEADLINE_MARGIN_S, b * RANK_BRIDGE_RETRY_DEADLINE_MARGIN_FRAC)


def _rank_bridge_retry_limit_enabled() -> bool:
    global _RANK_BRIDGE_RETRY_LIMIT_LOGGED
    raw = os.environ.get("MESH_RANK_BRIDGE_RETRY_LIMIT", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _RANK_BRIDGE_RETRY_LIMIT_LOGGED:
        _RANK_BRIDGE_RETRY_LIMIT_LOGGED = True
        logging.getLogger(__name__).info("RANK_BRIDGE_RETRY_LIMIT enabled=%s", int(enabled))
    return enabled
def _is_rank_bridge_slot_limit(exc: Exception) -> bool:
    return (
        isinstance(exc, DynError)
        and exc.status == D.REFUSED_LIMIT
        and "rank bridge" in str(exc)
        and _rank_bridge_retry_limit_enabled()
    )


def _retry_rank_bridge_slot_limit(call, *, deadline: float | None, budget_s: float = 0.0):
    """Bounded retry strictly for rank-bridge REFUSED_LIMIT (raised before seq/wire write)."""
    start = time.monotonic()
    eff_deadline = (
        deadline
        if deadline is not None
        else (start + float(budget_s) if budget_s > 0 else None)
    )
    eff_budget = (
        float(budget_s)
        if budget_s > 0
        else (max(0.0, eff_deadline - start) if eff_deadline is not None else 0.0)
    )
    margin_s = _rank_bridge_retry_margin_s(eff_budget)
    retry_cutoff = (eff_deadline - margin_s) if eff_deadline is not None else None
    while True:
        try:
            return call()
        except DynError as exc:
            if not _is_rank_bridge_slot_limit(exc) or retry_cutoff is None:
                raise
            remaining = retry_cutoff - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(0.01, remaining))
            if time.monotonic() >= retry_cutoff:
                raise


def _retry_read(read, budget_s, *, channel_errors=False, deadline=None, cancel=None, late_status=D.REFUSED_DEADLINE):
    """One bounded read budget; never convert a transient into withdrawal."""
    strict_deadline = deadline is not None
    deadline = min(deadline, time.monotonic()+budget_s) if deadline is not None else time.monotonic()+budget_s
    if cancel is not None and cancel.is_set():
        raise DynError(D.RETRY_UNAVAILABLE, "request cancelled")
    last_retry = None
    while True:
        if cancel is not None and cancel.is_set():
            raise DynError(D.RETRY_UNAVAILABLE, "request cancelled")
        try:
            if strict_deadline and time.monotonic() >= deadline:
                if last_retry is not None:
                    # No new read/effect starts after this allocation. Keep
                    # its last real refusal rather than manufacturing a
                    # different result at the loop boundary. An explicit
                    # deadline/UNKNOWN from an attempted call still passes
                    # through the original exception handling below.
                    raise last_retry
                raise DynError(D.REFUSED_DEADLINE, "request deadline", origin="remote")
            result = read()
            if (strict_deadline or budget_s > 0) and time.monotonic() >= deadline:
                raise DynError(late_status, 'late provider reply', origin='remote')
            if cancel is not None and cancel.is_set():
                raise DynError(late_status, 'request cancelled')
            return result
        except Exception as exc:
            retry_slot = False
            if isinstance(exc, DynError):
                retry_slot = _is_rank_bridge_slot_limit(exc)
                if exc.status not in _effective_read_transients() and not retry_slot:
                    raise
            elif channel_errors and isinstance(exc, OSError):
                # D's channel boundary classifies unavailable I/O explicitly.
                # Provider programming/shape errors use REFUSED_BINDING below.
                exc = DynError(D.RETRY_UNAVAILABLE, 'rank channel unavailable')
            else:
                raise DynError(D.REFUSED_BINDING, 'provider callable failed') from exc
            last_retry = exc
            if isinstance(exc, DynError) and retry_slot:
                cutoff = deadline - _rank_bridge_retry_margin_s(budget_s)
            else:
                cutoff = deadline
            remaining = cutoff - time.monotonic()
            if remaining <= 0:
                raise exc
            time.sleep(min(0.01, remaining))
            if time.monotonic() >= cutoff:
                raise exc


def _supervisor_fence_probe(ask):
    """``fenced()`` for the waits below: True only when the supervisor ITSELF answers that this incarnation
    is fenced or revoked (its ``Fence`` reply: a status other than OK, or a revoke id). A probe that is
    refused or fails proves nothing and counts as "not known": the supervisor asks the relays for its
    view before it answers, and relays that refuse it are exactly the state that is waited for."""
    def fenced():
        try:
            result = ask()
            return result.get('revoke_id') is not None or parse_status(result['status']) != D.OK
        except Exception:
            return False
    return fenced


def _hold_through_auth_refusal(call, wait_s, *, fenced=None, cancel=None, clock=time.monotonic, emit=None,
                               pause_s=1.0, alarm_every_s=60.0, probe_every_s=10.0, what='read'):
    """A rank-to-supervisor read of a learner whose run seals ``outage.relay_loss_wait_s``, held through
    ``REFUSED_AUTH`` and nothing else (every other refusal keeps the caller's own handling).

    Relays that serve again after the control store was without a quorum know no session of a learner
    whose session lapsed meanwhile, and refuse its supervisor's view request until one of its heartbeats
    is accepted again; the supervisor passes that refusal on. Before, such a read (a range lookup, the
    clock, a signature for a corpus request) ended the corpus reader at the first refusal. Here the same
    read is asked again every ``pause_s`` for up to ``wait_s``, with an alarm line when the hold begins
    and a cleared line when it ends. ``fenced`` (see ``_supervisor_fence_probe``) ends it at once.
    """
    say = emit if emit is not None else (lambda text: print(text, flush=True))
    since = alarmed_at = probed_at = None
    while True:
        if cancel is not None and cancel.is_set():
            raise DynError(D.RETRY_UNAVAILABLE, 'request cancelled')
        try:
            result = call()
        except DynError as exc:
            if exc.status != D.REFUSED_AUTH:
                raise
            now = clock()
            if fenced is not None and (probed_at is None or now - probed_at >= probe_every_s):
                probed_at = now
                if fenced():
                    say(f'relay_loss_AUTH_FENCED waiting_for={what!r}: the supervisor holds a fence or a '
                        f'revocation of this incarnation; not waited for')
                    raise
            if since is None:
                since = now
            waited = now - since
            if waited >= wait_s:
                say(f'relay_loss_GAVE_UP waited_s={waited:.0f} bound_s={wait_s:.0f} status={exc.status.name} '
                    f'waiting_for={what!r}')
                raise
            if alarmed_at is None or now - alarmed_at >= alarm_every_s:
                alarmed_at = now
                say(f'relay_loss_ALARM the relays refuse this learner for_s={waited:.0f} status={exc.status.name} '
                    f'waiting_for={what!r} asking again every {pause_s:.0f} s for up to {wait_s:.0f} s')
            if cancel is not None:
                cancel.wait(pause_s)
            else:
                time.sleep(pause_s)
            continue
        if since is not None:
            say(f'relay_loss_CLEARED waited_s={clock() - since:.0f} last_status=REFUSED_AUTH waiting_for={what!r}')
        return result


def _read_through_relay_loss(observe, attempt_budget_s, wait_s, *, cancel=None, clock=time.monotonic,
                             emit=None, alarm_after_s=5.0, alarm_every_s=60.0, pause_s=1.0,
                             what='authorization', stale_auth_s=None, fenced=None, probe_every_s=10.0):
    """The authorization read of a learner whose run seals ``outage.relay_loss_wait_s`` (RELAY_DEATH.md).

    The supervisor refuses the read with a transient status for as long as it holds no usable head:
    every relay unreachable, or the relays back but still catching up. Before, the rank asked again
    every 10 ms for ONE read budget and then ended, and its supervisor with it. Here the rank holds
    its training step (no optimizer update happens without a fresh authorization), asks once a
    second for up to ``wait_s``, prints an alarm and a health line, and goes on by itself with the
    first usable reply. Any other status ends the read at once, as before, with one exception:
    ``REFUSED_AUTH`` is waited for like a relay loss, inside the same ``wait_s``. Relays that have just
    been started again, or that serve again after the control store was without a quorum, know no
    session of this learner until one of its supervisor's heartbeats is accepted again, and the
    supervisor passes their refusal on ("current PullView refused"). That took longer than the 45 s this
    wait first allowed (a hardware run, 2026-12-16: the learner ended after 46 s and was joined again cold).
    The rank cannot tell that refusal from the one a fenced incarnation gets from a relay: both arrive
    as ``REFUSED_AUTH``. What it can tell: ``fenced`` (``_supervisor_fence_probe``) asks the supervisor
    whether IT holds a fence or revocation, and ends the read at once when it does; a revoked identity
    and a replaced incarnation come with their own statuses and end the read (or the supervisor) at
    once as before. A learner fenced without its supervisor learning of it stays held, and refused,
    until ``wait_s``. ``stale_auth_s`` (a number) restores a shorter bound for ``REFUSED_AUTH`` alone.
    The step is held throughout: no update is trained on a refused authorization.
    """
    import json as _json
    say = emit if emit is not None else (lambda text: print(text, flush=True))
    # A question that stays open. The supervisor does not pass a transient refusal of its relays on at
    # once: it asks them again every 10 ms for as long as this question's deadline allows, which is the
    # run's whole read budget (minutes). The alarm below was only printed between answers, so a learner
    # under relays that all answer with HEAD_STALE stood still without a line (a hardware run, drill 4: 6 min
    # 40 s). This thread prints it while the question is open; it ends with the read.
    open_question = {'since': None, 'held_since': None, 'alarmed': False}
    read_done = threading.Event()

    def watch_open_question():
        last_alarm = None
        pause = alarm_after_s
        while not read_done.wait(pause):
            pause = min(1.0, max(0.05, alarm_every_s / 4))
            since, now = open_question['since'], clock()
            if since is None or now - since < alarm_after_s:
                continue
            if last_alarm is not None and now - last_alarm < alarm_every_s:
                continue
            last_alarm = now
            open_question['alarmed'] = True
            held = now - (open_question['held_since'] if open_question['held_since'] is not None else since)
            say(f'relay_loss_ALARM no answer from the supervisor for_s={held:.0f} question_open_s={now - since:.0f} '
                f'waiting_for={what!r} training held (the supervisor is asking its relays again by itself) '
                f'for up to {wait_s:.0f} s')
            say('LEARNER_HEALTH ' + _json.dumps({'control': {
                'state': 'relays_unreachable', 'for_s': round(held, 1), 'status': 'NO_ANSWER',
                'pause': True, 'bound_s': int(wait_s), 'waiting_for': what}}, sort_keys=True))

    threading.Thread(target=watch_open_question, name='relay-loss-open-question', daemon=True).start()
    try:
        return _read_through_relay_loss_loop(
            observe, attempt_budget_s, wait_s, cancel, clock, say, alarm_after_s, alarm_every_s, pause_s, what,
            stale_auth_s, fenced, probe_every_s, open_question)
    finally:
        read_done.set()


def _read_through_relay_loss_loop(observe, attempt_budget_s, wait_s, cancel, clock, say, alarm_after_s,
                                  alarm_every_s, pause_s, what, stale_auth_s, fenced, probe_every_s, open_question):
    import json as _json
    first_fail = alarmed_at = auth_since = probed_at = None
    last = None
    while True:
        if cancel is not None and cancel.is_set():
            raise DynError(D.RETRY_UNAVAILABLE, 'request cancelled')
        asked_at = clock()
        deadline = asked_at + attempt_budget_s
        try:
            open_question['since'] = asked_at
            try:
                result = observe(deadline)
            finally:
                open_question['since'] = None
            if clock() < deadline:
                if alarmed_at is not None or auth_since is not None or open_question['alarmed']:
                    waited = clock() - (first_fail if first_fail is not None else asked_at)
                    say(f'relay_loss_CLEARED waited_s={waited:.0f} '
                        f'last_status={last.status.name if last is not None else "NO_ANSWER"}')
                    say('LEARNER_HEALTH ' + _json.dumps({'control': {'state': 'ok', 'waited_s': round(waited, 1)}},
                                                        sort_keys=True))
                return result
            exc = DynError(D.RETRY_UNAVAILABLE, 'late provider reply')
        except DynError as caught:
            if caught.status == D.REFUSED_AUTH and (stale_auth_s is None or stale_auth_s > 0):
                if fenced is not None and (probed_at is None or clock() - probed_at >= probe_every_s):
                    probed_at = clock()
                    # The supervisor may keep this question open too (relays that answer with a stale head
                    # in between): the thread above goes on alarming while it does.
                    open_question['since'] = probed_at
                    try:
                        known = fenced()
                    finally:
                        open_question['since'] = None
                    if known:
                        say(f'relay_loss_AUTH_FENCED waiting_for={what!r}: the supervisor holds a fence or a '
                            f'revocation of this incarnation; not waited for')
                        raise
                if auth_since is None:
                    auth_since = clock()
                    auth_bound = wait_s if stale_auth_s is None else stale_auth_s
                    say(f'relay_loss_AUTH_REFUSED waiting_for={what!r}: training held, asking again for up to '
                        f'{auth_bound:.0f} s (relays that were started again, or that serve again after the control '
                        f'store was away, know no session of this learner until its next accepted heartbeat)')
                if stale_auth_s is not None and clock() - auth_since >= stale_auth_s:
                    say(f'relay_loss_AUTH_REFUSED still refused after {clock() - auth_since:.0f} s: giving up')
                    raise
            elif caught.status not in _effective_read_transients() and not _is_rank_bridge_slot_limit(caught):
                raise
            exc = caught
        except OSError:
            exc = DynError(D.RETRY_UNAVAILABLE, 'rank channel unavailable')
        last = exc
        now = clock()
        if first_fail is None:
            # From when the refused question was ASKED: the time the supervisor kept it open is part of the hold.
            first_fail = open_question['held_since'] = asked_at
        waited = now - first_fail
        if waited >= wait_s:
            say(f'relay_loss_GAVE_UP waited_s={waited:.0f} bound_s={wait_s:.0f} status={exc.status.name}')
            raise exc
        if (alarmed_at is None and waited >= alarm_after_s) or (
                alarmed_at is not None and now - alarmed_at >= alarm_every_s):
            alarmed_at = now
            cause = ('the relays refuse this learner' if exc.status == D.REFUSED_AUTH
                     else 'no usable head from any relay')
            say(f'relay_loss_ALARM {cause} for_s={waited:.0f} status={exc.status.name} '
                f'waiting_for={what!r} training held, asking again every {pause_s:.0f} s for up to {wait_s:.0f} s')
            say('LEARNER_HEALTH ' + _json.dumps({'control': {
                'state': 'relays_unreachable', 'for_s': round(waited, 1), 'status': exc.status.name,
                'pause': True, 'bound_s': int(wait_s), 'waiting_for': what}}, sort_keys=True))
        if cancel is not None:
            cancel.wait(pause_s)
        else:
            time.sleep(pause_s)


def _sealed_relay_loss_wait_s(run_object):
    """``legacy_trunk_home.outage.relay_loss_wait_s`` of the run object; ``None`` when not sealed."""
    home = run_object.get('legacy_trunk_home') if isinstance(run_object, dict) else None
    outage = home.get('outage') if isinstance(home, dict) else None
    value = outage.get('relay_loss_wait_s') if isinstance(outage, dict) else None
    return int(value) if type(value) is int and value > 0 else None


class SupervisorJoinService:
    """D/L1 mounts request() only on its authenticated rank-0 request channel.

    The session/identity and RpcSigner stay here. There is no TrainerDataClient
    on this path: L2 constructs that client and owns its state/on_fence lifecycle.
    """
    def __init__(self, learner, *, member_table_env=None, fleet=None):
        require(learner._data is None and not learner._rank_client_bound, D.REFUSED_STATE,
                'one rank-side data client per incarnation')
        learner._rank_client_bound = True
        self.learner = learner
        self.fleet = fleet
        self.cpu_issued_ranges=None
        if fleet is not None and 'cpu_execution' in learner.run_object:
            from mesh.runtime.fleet_grant_reads import CpuIssuedRanges
            self.cpu_issued_ranges=CpuIssuedRanges(fleet)
            learner._wire.complete_fanout=True
            learner._wire.faa_submit_fanout=True
            learner._wire.departure_fanout=True
        elif fleet is not None and 'native_input_completion' in learner.run_object:
            from mesh.runtime.fleet_native_grant_reads import NativeIssuedRanges
            self.cpu_issued_ranges = NativeIssuedRanges(fleet)
            learner._wire.complete_fanout = True
        # G's sealer supplies the signed artifact; absence stays absent on wire.
        self.member_table_env = member_table_env
        self._issue_withdrawn = False
        self._withdrawal_reason = None
        self._holding = False
        self._read_budget_s = learner.run_object['limits']['rpc_query_deadline_ms']/1000
        self._submit_budget_s = learner.run_object['limits']['rpc_submit_deadline_ms']/1000
        self._ready_deadline = None
        self._control_lock = threading.RLock()
        self._request_scope = threading.local()

    def _withdraw(self, reason):
        self._issue_withdrawn = True
        self._withdrawal_reason = self._withdrawal_reason or reason
        self._holding = False
        self._ready_deadline = None

    def request(self, op, body, *, deadline=None, cancel=None):
        if op == 'CpuGrantDispatch':
            from mesh.runtime.cpu_grant_dispatch import dispatch
            require(deadline is not None, D.REFUSED_DEADLINE)
            return dispatch(self, body, deadline=deadline, cancel=cancel)
        original_observation_end=None
        if (op in ('Range','OpeningObserve','CpuCohortStep','CpuFaaWorkContext','CpuFaaWorkImported','CpuFaaRoundContext',
                   'CpuTrainedCaptureContext','CpuTrainedObserve')
                and self.cpu_issued_ranges is not None):
            # Reserve response time BEFORE joining the observation queue.
            # Allocating only after that wait leaves a late full source cut
            # almost no time to return its refusal over the original MAC.
            # These operations are pure: no prepared identity/deadline can
            # enter this allocation, and fresh queries repeat every proof.
            started=time.monotonic()
            original_observation_end=deadline if deadline is not None else started+self._read_budget_s
            deadline=started+max(0,original_observation_end-started)*.8
        if op in ('CpuFaaSeedAuthority','TrainerMounts','CompleteReceipt',
                  'NativeSource','NativeSourceRead','NativeCheckpointSource','NativeCheckpointRead',
                  'NativeClass','NativeClassCheck','NativeBatchInputs',
                  'NativeReplayClock','NativeReplayClockBind','NativeReplayClockRead',
                  'NativeReplayBatchInputs','NativeRecomputeSource','NativeReplayWorkerSource','NativeReplayWorkerContext',
                  'NativeReplayWorkerRead','NativeScheduledWorker','NativeGrantRelay','NativeVerificationInbox','NativeFoldSourceRead','NativeFoldSourceContext','NativeFoldPacketWork','NativeFoldOwnerWork','NativeTrainedProofWork','NativeTrainedProofSign','NativeFoldObservationSign','NativeFoldObservationRead',
                  'NativeReplayJobSign','NativeReplayObservationSign','NativeReplayJobRead','NativeReplayWorkerBatch','NativeReplayObservationRead','NativeReplayWorkerClock','NativeReplayWorkerSources',
                  'NativeFaaSnapshot','NativeFaaTarget','NativeFaaColdInstalled','NativeTrunkInstalled','NativeHydrate','NativeStateSnapshot','NativeStateInstalled','NativeAcceptedResult','NativeOwnerNumericalCapture','NativeContributionPrepare','NativeContributionRead','NativeContributionPending','NativeBlockContributionPrepare','NativeBlockContributionRead','NativeBlockContributionPending','NativeLearnerReplayState','NativeTrainingReceipt','NativeProductiveObservation','NativeFaaWorkSign','NativeTrainingSign','NativeTrainingCommitSign','NativeHandoffSnapshot','NativeHandoffInstalled',
                  'NativeHandoffObserve','NativeHandoffDonor','NativeHandoffWork',
                  'NativeFaaFirstWork','NativeFaaFirstSign','NativeFaaRoundSign','NativeFaaRoundWork','NativeFaaCopyWork','NativeFirstProofWork','NativeFirstProofSign','NativeBootstrap','NativeBootstrapInstalled','NativeOpeningReadyObserve','NativeOpeningComplete','NativeDrainObserve',
                  'NativeCausalNativeExport','NativeDeparturePrepare','NativeDepartureProof','NativeDepartureObserve','NativeDepartureInbox') or (
                op == 'Range' and self.cpu_issued_ranges is not None):
            # This pure query includes its learner/queue/source checks.
            # A long MAC caller cannot enlarge the signed query allocation.
            query_end=time.monotonic()+self._read_budget_s
            deadline=query_end if deadline is None else min(deadline,query_end)
        self._request_scope.deadline, self._request_scope.cancel = deadline, cancel
        if deadline is None and cancel is None:
            return self._scoped_request(op, body)
        wire = self.learner._wire
        try:
            with wire.scope(deadline=deadline, cancel=cancel):
                return self._scoped_request(op, body)
        except DynError as exc:
            if (original_observation_end is not None and exc.status==D.REFUSED_DEADLINE
                    and deadline <= time.monotonic() < original_observation_end):
                raise DynError(D.RETRY_UNAVAILABLE,'original CPU source observation unavailable') from None
            raise

    def _scoped_request(self, op, body):
        # The capture context verifies G and opening on a single cut. Its
        # closing fence and head checks do not use the permission latches.
        if op == 'CpuTrainedCaptureContext' and self.cpu_issued_ranges is not None:
            return self._bounded_request(op, body)
        # Capture verifies the physical pages and original G work before its
        # bounded journal transaction. Capture status, page custody and fold
        # preparation also use their own locks and do not change permission latches.
        if op in ('CpuTrainedObserve', 'CpuTrainedCapture', 'CpuTrainedCaptureStatus',
                  'StatePageInventory', 'StatePageStage', 'CpuFoldCandidate') and self.cpu_issued_ranges is not None:
            return self._bounded_request(op, body)
        # Settlement, CPU owner preparation/sends and pure native target
        # reads have their own concurrency guards.
        # Keep permission latches on the control-observation queue.
        # A physical page read checks its original detached bytes and closes
        # against fleet lifetime. It does not inspect or change permission latches.
        # CompleteReceipt verifies a single signed cut and its closing fences.
        # It never writes the delivery journal or changes a permission latch.
        if op in ('Complete', 'StatePageRead', 'NativeSource', 'NativeSourceRead') or (op in ('CompleteReceipt',
                'OwnerPrepare','OwnerPrepareUpload','OwnerPrepareUploadPages',
                'OwnerSend','OwnerSendMany','OwnerRelays','OwnerHead',
                'CpuFaaTrainedSnapshot','CpuFaaTrainedInstalled','CpuCausalNativeExport',
                'CpuContributionPending','CpuTrainedSnapshot','CpuTrainedInstalled',
                'CpuContributionPrepare','CpuHandoffPrepare','CpuHandoffSnapshot','CpuHandoffInstalled',
                'CpuDrainObserve','CpuDrainFinish', 'Source')
                and self.cpu_issued_ranges is not None):
            # The learner serializes its own checks/updates; immutable cuts
            # repeat every original closing source/floor check under their
            # own bounded locks. Independent target IO creates no mutation
            # and must not queue behind its sibling's full native proof.
            # Preparation still performs the original full learner check,
            # then serializes signatures/pending allocation under the fleet
            # and journal locks. Its immutable submit budget must not queue
            # behind an unrelated completed observation before signing.
            # Pending sends retain their journal/per-peer locks and ORIGINAL
            # budgets, unaffected by these independent operations.
            # OwnerHead is also a pure cut read: its full learner/view/fence
            # checks own their locks, and must not wait behind unrelated
            # native source IO on the control-observation queue.
            # Canonical FAA transfers/reports likewise retain their original
            # cut, caller, journal and closing guards. The rank's resident
            # model mutex separately owns physical install and readback.
            # E2 snapshots and install reports likewise guard the model pages
            # and journaled evidence independently of the permission latches.
            # Drain observation serializes its order and held-block replay in
            # CpuDrainSources under the original caller and learner fences.
            # Finish serializes retirement on the fleet and journal locks.
            # A waiting retirement writer must leave the live fence observable.
            # Corpus delivery uses its own accepted cut and checks the learner
            # again on return. A slow tile read must leave Fence available.
            # Contribution verification holds its own fleet and journal locks
            # through signing and persistence. Fence observations can run throughout.
            # The handoff signer takes its own bounded journal reservation
            # after comparing the locked rank capture with the committed E bytes.
            # The target also verifies SEALED bytes independently. Its fleet
            # lock guards page I/O and its journal serializes the first READY.
            # The native checkpoint independently verifies its live cut and
            # every physical relay. Its exporter serializes SQLite retention.
            return self._bounded_request(op, body)
        # The work signer checks the learner and journals one signature per
        # capture. A queued journal write must leave the rank fence readable.
        if op == 'CpuWorkSign' and self.cpu_issued_ranges is not None:
            return self._bounded_request(op, body)
        deadline = self._request_scope.deadline
        if deadline is None:
            with self._control_lock:
                return self._bounded_request(op, body)
        from mesh.runtime.committed_reads import ReadBudget
        started = time.monotonic()
        # A background observation can own this lock while native adoption
        # is pending. Queueing is not authorization or a mutation: refuse
        # before the original MAC deadline instead of killing the channel.
        # Do NOT replace request_scope/wire/pending deadlines with this queue
        # allocation. Once acquired every operation keeps its original budget.
        queue_end = started + max(0,deadline-started)*.8
        with ExitStack() as stack:
            try:
                stack.enter_context(ReadBudget(queue_end,self._request_scope.cancel).locked(self._control_lock))
            except DynError as exc:
                if exc.status == D.REFUSED_DEADLINE and time.monotonic() < deadline:
                    raise DynError(D.RETRY_UNAVAILABLE,'supervisor control observation busy') from None
                raise
            return self._bounded_request(op, body)

    def _bounded_request(self, op, body):
        try:
            if op in ('Permission','Fence','Clock','PermissionCheck','TrainerMounts') and self.cpu_issued_ranges is not None:
                # These are observations, never effects. Leave response time
                # within the ORIGINAL MAC query instead of retrying until its
                # last instant and closing the whole generation channel.
                deadline=self._request_scope.deadline
                if deadline is None:deadline=time.monotonic()+self._read_budget_s
                read_end=time.monotonic()+max(0,deadline-time.monotonic())*.8
                try:
                    with self.learner._wire.scope(deadline=read_end,cancel=self._request_scope.cancel):
                        return _retry_read(lambda:self._request(op,body),self._read_budget_s,
                            deadline=read_end,cancel=self._request_scope.cancel)
                except DynError as exc:
                    if exc.status == D.REFUSED_DEADLINE and time.monotonic() < deadline:
                        raise DynError(D.RETRY_UNAVAILABLE,'CPU authorization read slice ended') from None
                    raise
            if op in ('Source','IssueReceipt','CompleteReceipt','CpuFaaSeedAuthority') and self.cpu_issued_ranges is not None:
                deadline=self._request_scope.deadline
                if deadline is None:deadline=time.monotonic()+self._read_budget_s
                read_end=time.monotonic()+max(0,deadline-time.monotonic())*.8
                try:
                    with self.learner._wire.scope(deadline=read_end,cancel=self._request_scope.cancel):
                        return self._request(op,body)
                except DynError as exc:
                    if (exc.status == D.REFUSED_DEADLINE and time.monotonic() < deadline
                            and (op != 'CompleteReceipt' or time.monotonic() >= read_end)):
                        raise DynError(D.RETRY_UNAVAILABLE,'corpus read slice ended before original query deadline') from None
                    raise
            if op in ('Issue', 'Complete', 'Abandon'):
                end = self._request_scope.deadline
                if end is None:
                    end = time.monotonic() + self._submit_budget_s

                def submit():
                    try:
                        reply = self._request(op, body)
                    except GrantPreparationExpired:
                        if time.monotonic() >= end:
                            raise
                        raise DynError(D.RETRY_UNAVAILABLE, 'grant preparation busy') from None
                    status = parse_status(reply['status'])
                    if status in READ_TRANSIENTS:
                        raise DynError(status)
                    return reply
                if op in ('Issue','Complete') and self.cpu_issued_ranges is not None:
                    attempt_end=time.monotonic()+max(0,end-time.monotonic())*.8
                    # Shorten this transport wait, never renew a signed
                    # mutation. An unknown send remains unknown, retaining
                    # its exact original signed G request and report deadline.
                    # Leave response time inside this original MAC caller.
                    with self.learner._wire.scope(deadline=attempt_end,cancel=self._request_scope.cancel):
                        return _retry_read(submit,self._submit_budget_s,deadline=attempt_end,
                            cancel=self._request_scope.cancel,late_status=D.UNKNOWN_COMMIT)
                return _retry_read(submit, self._submit_budget_s,
                    deadline=self._request_scope.deadline, cancel=self._request_scope.cancel,
                    late_status=D.UNKNOWN_COMMIT)
            if op == 'Range' and self.cpu_issued_ranges is not None:
                from mesh.runtime.committed_reads import ReadBudget
                budget = ReadBudget(self._request_scope.deadline, self._request_scope.cancel)
                delivery = self.cpu_issued_ranges.delivery(body['range_id'], budget)
                if delivery is not None:
                    # The control lock serializes Issue, Range and Acknowledge.
                    # A delivered Issue waits for its exact source on the next rank query.
                    return self._request(op, body, delivery=delivery)
            if op in ('Describe', 'Clock', 'Range', 'Permission', 'Fence', 'PermissionCheck', 'Source', 'OwnerFramePending', 'StatePageRead'):
                # A frame outcome lookup is read-only. An adoption/learner
                # lock can refuse before reading the journal, just as it can
                # refuse the other observations. Retry inside this original
                # IPC query budget; no frame preparation is performed here.
                return _retry_read(lambda: self._request(op, body), self._read_budget_s,
                    deadline=self._request_scope.deadline, cancel=self._request_scope.cancel)
            if op in ('OwnerRetire','StatePageStage'):
                # Exact local page bytes are idempotent by CID, as retirement
                # is by its retained successful handle. A moving view can
                # refuse BEFORE the local journal transaction. Retry those
                # identical inputs with every live authority check, inside
                # this original IPC budget, including after a lost local ACK.
                return _retry_read(lambda: self._request(op, body), self._submit_budget_s,
                    deadline=self._request_scope.deadline, cancel=self._request_scope.cancel)
            return self._request(op, body)
        except DynError as exc:
            if op in ('Issue', 'Complete', 'Abandon'):
                from mesh.runtime.join_rpc import GrantChannelWaitExpired
                if isinstance(exc, GrantChannelWaitExpired) and self.cpu_issued_ranges is not None:
                    end = self._request_scope.deadline
                    if end is None or time.monotonic() < end:
                        return dict(status=int(D.RETRY_UNAVAILABLE), body={})
                if exc.status == D.UNKNOWN_COMMIT:
                    raise
                return dict(status=int(exc.status), body={})
            raise
        except Exception:
            import sys as _sys, traceback as _tb
            print(f'[join-provider] unexpected exception in {op}:', file=_sys.stderr, flush=True)
            _tb.print_exc(file=_sys.stderr)
            if op in ('Issue', 'Complete', 'Abandon'):
                return dict(status=int(D.REFUSED_BINDING), body={})
            raise DynError(D.REFUSED_BINDING, 'provider callable failed') from None

    def _revocation_id(self):
        k = self.learner
        if k.gate.fence is not None:
            return k.gate.fence['revoke_id']
        return None

    def _fence(self):
        k = self.learner
        status = D.OK
        require(not k.closed and not k.stopped, D.REFUSED_STATE)
        if not k.gate.revoked:
            k._check()
        if k.gate.fence is None and k.gate.revoked:
            k._notify_fence()
        if k.gate.revoked or k.gate.fence is not None:
            status = D.REFUSED_AUTH
        return dict(revoke_id=self._revocation_id(), status=int(status))

    def _permission(self):
        # Provider v1 P-1..P-3: report HOLD immediately; L2 parks ranks, samples
        # Clock and polls Permission at the boundary before any data/report.
        k = self.learner
        if self._withdrawal_reason is not None:
            return dict(reason=self._withdrawal_reason)

        if k.closed or k.stopped:
            reason = 'stopped'
        elif k.gate.revoked or k.gate.fence is not None:
            reason = 'revoked'
        else:
            k._check()
            reason = k.gate.permission_reason
        if reason is not None:
            self._withdraw(['withdraw', reason] if reason == 'committed_cut' else reason)
        elif k.gate.hold_reason is None:
            self._holding = False
            self._ready_deadline = None
        else:
            hold = k.gate.hold_reason
            self._holding = True
            if hold.startswith('handoff:'):
                self._ready_deadline = None
            else:
                if self._ready_deadline is None:
                    self._ready_deadline = time.monotonic()+k.run_object['timing']['T_ready']/1000
                if time.monotonic() >= self._ready_deadline:
                    self._withdraw('ready_timeout')
                    return dict(reason=self._withdrawal_reason)
            return dict(reason=['hold', hold])
        return dict(reason=self._withdrawal_reason)

    def _request(self, op, body, *, delivery=None):
        k = self.learner
        if op in ('NativeSource','NativeSourceRead','NativeCheckpointSource','NativeCheckpointRead',
                  'NativeClass','NativeClassCheck','NativeBatchInputs',
                  'NativeReplayClock','NativeReplayClockBind','NativeReplayClockRead',
                  'NativeReplayBatchInputs','NativeRecomputeSource','NativeReplayWorkerSource','NativeReplayWorkerContext',
                  'NativeReplayWorkerRead','NativeScheduledWorker','NativeGrantRelay','NativeVerificationInbox','NativeFoldSourceRead','NativeFoldSourceContext','NativeFoldPacketWork','NativeFoldOwnerWork','NativeTrainedProofWork','NativeTrainedProofSign','NativeFoldObservationSign','NativeFoldObservationRead',
                  'NativeReplayJobSign','NativeReplayObservationSign','NativeReplayJobRead','NativeReplayWorkerBatch','NativeReplayObservationRead','NativeReplayWorkerClock','NativeReplayWorkerSources',
                  'NativeFaaSnapshot','NativeFaaTarget','NativeFaaColdInstalled','NativeTrunkInstalled','NativeHydrate','NativeStateSnapshot','NativeStateInstalled','NativeAcceptedResult','NativeOwnerNumericalCapture','NativeContributionPrepare','NativeContributionRead','NativeContributionPending','NativeBlockContributionPrepare','NativeBlockContributionRead','NativeBlockContributionPending','NativeLearnerReplayState','NativeTrainingReceipt','NativeProductiveObservation','NativeFaaWorkSign','NativeTrainingSign','NativeTrainingCommitSign','NativeHandoffSnapshot','NativeHandoffInstalled',
                  'NativeHandoffObserve','NativeHandoffDonor','NativeHandoffWork',
                  'NativeFaaFirstWork','NativeFaaFirstSign','NativeFaaRoundSign','NativeFaaRoundWork','NativeFaaCopyWork','NativeFirstProofWork','NativeFirstProofSign','NativeBootstrap','NativeBootstrapInstalled','NativeOpeningReadyObserve','NativeOpeningComplete','NativeDrainObserve',
                  'NativeCausalNativeExport','NativeDeparturePrepare','NativeDepartureProof','NativeDepartureObserve','NativeDepartureInbox','NativeDrainFinish'):
            require(self.fleet is not None, D.RETRY_UNAVAILABLE)
            return self.fleet.request(op, body, deadline=self._request_scope.deadline,
                                      cancel=self._request_scope.cancel)
        if op in ('TrainerMounts', 'OwnerFrame', 'OwnerFramePending', 'OwnerPrepare', 'OwnerPrepareUpload', 'OwnerPrepareUploadPages', 'OwnerSend', 'OwnerSendMany', 'OwnerPending', 'OwnerRetire',
                  'CpuHydrate','CpuDrainControls','CpuDrainFinish','CpuRecipe','CpuCausalExport','CpuCausalNativeExport', 'CpuWorkSign', 'OpeningObserve', 'OpeningReady', 'OpeningReadyPaged', 'StatePageStage',
                  'StatePageRead', 'StatePageInventory', 'CpuInitialObserve', 'CpuInitialSnapshot', 'CpuInitialInstalled', 'CpuTrainedCapture', 'CpuTrainedCaptureStatus', 'CpuTrainedCaptureContext',
                  'CpuContributionPrepare', 'CpuContributionPending', 'CpuFoldCandidate',
                  'CpuTrainedObserve','CpuTrainedSnapshot','CpuTrainedInstalled','CpuOpeningReadyObserve','OwnerRelays',
                  'CpuCohortStep','CpuFaaSnapshot','CpuFaaInstalled','CpuFaaSeedAuthority','CpuFaaWorkPrepare','CpuFaaWorkContext','CpuFaaWorkImported','CpuFaaRoundContext','CpuFaaTrainedSnapshot','CpuFaaTrainedInstalled','OwnerHead','CpuDrainObserve','CpuHandoffPrepare','CpuHandoffSnapshot','CpuHandoffInstalled'):
            require(self.fleet is not None, D.RETRY_UNAVAILABLE, 'supervisor fleet mount unavailable')
            if op in ('OwnerSend','OwnerSendMany','OwnerRelays') and self.cpu_issued_ranges is not None:
                end=self._request_scope.deadline
                require(end is not None,D.REFUSED_DEADLINE)
                attempt_end=time.monotonic()+max(0,end-time.monotonic())*.8
                # Bound the COMPLETE original attempt, including learner and
                # physical target checks and transport cancellation. The
                # retained frame/signature/deadline remain unchanged; the
                # fleet passes this shorter cancellation to its real send.
                try:
                    with k._wire.scope(deadline=attempt_end,cancel=self._request_scope.cancel):
                        return self.fleet.request(op,body,deadline=attempt_end,
                            cancel=self._request_scope.cancel)
                except DynError as exc:
                    if (op == 'OwnerRelays' and exc.status == D.REFUSED_DEADLINE
                            and time.monotonic() < end):
                        # Pure target input has no ambiguous effect. Its
                        # initial learner/view checks belong to this same
                        # allocation, before the native proof's own slice.
                        raise DynError(D.RETRY_UNAVAILABLE,'original relay query input unavailable') from None
                    raise
            return self.fleet.request(op, body, deadline=self._request_scope.deadline,
                                      cancel=self._request_scope.cancel)
        if op == 'PermissionCheck':
            perm = self._permission()
            reason = perm['reason']
            if reason is not None:
                return dict(reason=reason, fence_status=int(D.OK))
            fence = self._fence()
            revoke_id = fence['revoke_id']
            fence_status = int(fence['status'])
            if revoke_id is not None or parse_status(fence_status) != D.OK:
                out = dict(fence_status=fence_status)
                if revoke_id is not None:
                    out['revoke_id'] = revoke_id
                return out
            require(not k.closed, D.REFUSED_STATE)
            require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)
            try:
                k._check()
            except DynError as exc:
                if exc.status == D.INCARNATION_STALE or k.gate.revoked or k.gate.fence is not None:
                    raise DynError(D.REFUSED_AUTH, 'own incarnation revoked') from None
                raise
            return dict(fence_status=fence_status, clock=k._read_clock(k._clock_source))
        if op == 'Fence':
            return self._fence()
        if op == 'Permission':
            return self._permission()
        require(not k.closed, D.REFUSED_STATE)
        if op == 'Describe':
            k._check()
            extra = {}
            if k.run_object.get('v') == 2:
                accepted = k.session.keeper.current()
                require(accepted is not None, D.HEAD_STALE)
                extra['policy'] = blob(k.session.keeper.fetch, accepted.head['policy_cid'])
            if k._learner_proof_provider is not None and not k.session.join.reply_envelope:
                lp = k._learner_proof_provider()
                if lp:
                    extra['learner_proof'] = lp
            # sealed validator rotation only: the links this supervisor holds, for the rank's own check of the
            # admission record (empty, and the answer unchanged, in every other run)
            from mesh.control import validator_set as _validator_set
            extra.update(_validator_set.describe_extra(k.run_object))
            return dict(participant_id=k.pid, incarnation=k.inc,
                composer_ids=list(k.composer_ids), run_object_cid=k.run_object_cid,
                run_object_env=blob(k.session.keeper.fetch, k.run_object_cid),
                manifest_env=k.manifest_env, member_table_env=self.member_table_env,
                join_reply_env=k.session.join.reply_envelope, **extra)
        if op == 'Acknowledge':
            require(body.get('method') in ('Issue', 'Complete', 'Abandon'))
            if body['method'] == 'Issue' and self.cpu_issued_ranges is not None:
                from mesh.runtime.committed_reads import ReadBudget
                now = time.monotonic()
                end = now + self._submit_budget_s
                if self._request_scope.deadline is not None:
                    end = min(end, self._request_scope.deadline)
                budget = ReadBudget(now + .8 * (end - now), self._request_scope.cancel)
                self.cpu_issued_ranges.acknowledge(body['body'], budget=budget)
            # Retire the original envelope only after the delivery journal
            # has accepted the acknowledgement. Either step is idempotent.
            k._grant_transport.acknowledge(body['method'], body['body'])
            return {}
        if op == 'SignCanonHttp':
            k._check()
            require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)
            require(isinstance(body, dict) and set(body) == {'method', 'path'}, D.REFUSED_BINDING)
            from mesh.data.canon_trust import sign_block_http_request
            import os as _os
            now_ms = time.time_ns() // 1_000_000
            nonce = _os.urandom(12).hex()
            headers = sign_block_http_request(
                method=str(body['method']),
                path=str(body['path']),
                node_seed=k.identity.seed,
                incarnation=k.inc,
                binding=S.binding_of(k.run_object),
                timestamp_ms=now_ms,
                nonce=nonce,
            )
            return {'headers': headers}
        if op == 'Abandon':
            if isinstance(body, dict) and body.get('kind') == 'corrupt_block':
                require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)
            else:
                # A5-05: L2 stops its stream BEFORE calling client.on_fence().
                # Never send Abandon from view refresh/notification itself.
                require(k.gate.fence is not None
                        and body == dict(fence_id=k.gate.fence['revoke_id']), D.REFUSED_AUTH)
        elif op != 'Complete':
            require(op in ('Issue', 'IssueReceipt', 'CompleteReceipt', 'Range', 'Clock', 'Source'), D.RECORD_REJECTED)
            require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)
            try:
                if op != 'Issue':
                    k._check()
            except DynError as exc:
                if exc.status == D.INCARNATION_STALE or k.gate.revoked or k.gate.fence is not None:
                    # Name the original refusal: the status below ends the learner.
                    print(f'[join-provider] {op} view check refused: original={exc.status.name} '
                          f'detail={str(exc)[:200]!r} revoked={k.gate.revoked} fenced={k.gate.fence is not None}',
                          file=sys.stderr, flush=True)
                    raise DynError(D.REFUSED_AUTH, 'own incarnation revoked') from None
                raise
            if op == 'Issue':
                # P-4: only withdrawal-class states refuse Issue. Holds are
                # enforced at the trainer boundary, never by this RPC gate.
                from mesh.runtime.join_dynamic import ObservationWaitExpired
                try:
                    self._permission()
                except ObservationWaitExpired:
                    # The CPU worker uses a shorter read allocation before dispatch.
                    # Only the original caller can still have time after that wait.
                    end = self._request_scope.deadline
                    if self.cpu_issued_ranges is None or end is None or time.monotonic() >= end:
                        raise
                    raise DynError(D.RETRY_UNAVAILABLE, 'Issue waiting for learner observation') from None
                require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)
                require(not self._issue_withdrawn, D.REFUSED_STATE)
        if op == 'IssueReceipt':
            require(self.cpu_issued_ranges is not None,D.REFUSED_POLICY)
            deadline,cancel=k._wire.request_context
            require(deadline is not None,D.REFUSED_DEADLINE)
            return self.cpu_issued_ranges.resolve(body,deadline=deadline,cancel=cancel)
        if op == 'CompleteReceipt':
            require(self.cpu_issued_ranges is not None,D.REFUSED_POLICY)
            deadline,cancel=k._wire.request_context
            require(deadline is not None,D.REFUSED_DEADLINE)
            return self.cpu_issued_ranges.resolve_complete(body,deadline=deadline,cancel=cancel)
        if op == 'Source':
            require(set(body) == {'cid', 'token_count'}, D.REFUSED_BINDING)
            require(callable(getattr(k, 'corpus_source', None)), D.RETRY_UNAVAILABLE)
            if self.cpu_issued_ranges is not None:
                deadline,cancel=k._wire.request_context
                from mesh.runtime.committed_reads import ReadBudget
                def check_learner():
                    k._check()
                    require(not k.gate.revoked and k.gate.fence is None, D.REFUSED_AUTH)

                raw = k.corpus_source(body['cid'], body['token_count'], deadline=deadline,
                                      cancel=cancel, check_learner=check_learner)
                ReadBudget(deadline,cancel).check()
                return dict(raw=raw)
            return dict(raw=k.corpus_source(body['cid'], body['token_count']))
        if op == 'Range':
            if delivery is not None:
                return self.cpu_issued_ranges.lookup(body['range_id'], deadline=self._request_scope.deadline,
                    cancel=self._request_scope.cancel, delivery=delivery)
            if self.cpu_issued_ranges is not None:
                cut = self.fleet.reads.cut(deadline=self._request_scope.deadline, cancel=self._request_scope.cancel)
                from mesh.control import open_admission as _OA_jp
                if _OA_jp.is_enabled(cut._run) and _OA_jp.light_heads_enabled(cut._run):
                    admit_reader = getattr(cut, '_open_admission_reader', None)
                    require(
                        admit_reader is not None and callable(getattr(admit_reader.store, 'lookup_grant', None)),
                        D.RETRY_UNAVAILABLE,
                        'open admission grant lookup unavailable under light heads',
                    )
                    from mesh.data import grants as _G_jp
                    gres = admit_reader.store.lookup_grant(k.pid, k.inc, range_id=body['range_id'])
                    gr_raw = gres.get('grant_range_raw')
                    require(gr_raw is not None, D.REFUSED_STATE, 'range record absent under light heads')
                    grant = _G_jp.RANGE.decode(gr_raw)
                    require(
                        (grant['participant_id'], grant['incarnation']) == (k.pid, k.inc),
                        D.REFUSED_AUTH,
                        'range does not belong to caller',
                    )
                    return grant
                return cut.lookup_range(body['range_id'])
            return k._lookup_range(body['range_id'])
        if op == 'Clock':
            return k._read_clock(k._clock_source)
        transport_options = {}
        if self.cpu_issued_ranges is not None and op in ('Issue', 'Complete'):
            from mesh.runtime.committed_reads import ReadBudget
            deadline, cancel = k._wire.request_context
            transport_options['prepare_budget'] = ReadBudget(deadline, cancel)
        if op == 'Issue':
            require((body.get('participant_id'), body.get('incarnation')) == (k.pid, k.inc),
                    D.WRONG_INCARNATION)
        peer = None
        if op == 'Complete' and self.cpu_issued_ranges is not None:
            deadline, cancel = k._wire.request_context
            try:
                peer = self.cpu_issued_ranges.route(body['range_id'], deadline=deadline, cancel=cancel)
            except DynError as exc:
                # This wait precedes signing and dispatch. Only the original
                # submission deadline can report that the submission expired.
                end = self._request_scope.deadline
                if exc.status == D.REFUSED_DEADLINE and (end is None or time.monotonic() < end):
                    raise DynError(D.RETRY_UNAVAILABLE, 'Complete route lookup busy') from None
                raise
        if peer is not None and callable(getattr(k._wire.pool,'call_peer',None)):
            # Reuse the verified recipient which served this original Issue.
            # Y still checks its current relay membership; G still performs
            # every original signature/source/lease/fence/CAS check. No grant
            # authority, bytes or deadline comes from this routing hint.
            deadline,cancel=k._wire.request_context
            try:
                with k._wire.scope(deadline=deadline,cancel=cancel,peer_id=peer):
                    reply = k._grant_transport(op, body, **transport_options)
            except DynError as exc:
                # Y rejected the named peer BEFORE invocation. Fall back to
                # its current selection with the SAME cached original RPC.
                # Server refusals are returned replies, never caught here.
                if exc.status!=D.NOT_IN_RELAY_SET:raise
                reply = k._grant_transport(op, body, **transport_options)
        else:
            reply = k._grant_transport(op, body, **transport_options)
        if op == 'Issue' and reply.ok and self.cpu_issued_ranges is not None:
            try:
                self.cpu_issued_ranges.remember(body, reply)
            except Exception as exc:
                # G already returned success. A failed local checkpoint cannot
                # authorize retrying Issue. Recover its original accepted receipt.
                # Name the original failure: the status below carries none of it to the rank.
                print(f'[join-provider] Issue delivery record failed: {type(exc).__name__}: {str(exc)[:300]!r} '
                      f'status={getattr(getattr(exc, "status", None), "name", None)}', file=sys.stderr, flush=True)
                raise DynError(D.UNKNOWN_COMMIT, 'successful Issue delivery was interrupted') from exc
        if op == 'Issue' and reply.status == D.REFUSED_STATE:
            self._withdraw('issue_refused_state')
        # C-RC2-26 / provider v1: Complete and Abandon carry the authority's
        # statuses unchanged, even when a local view has withdrawn permission.
        if op == 'Abandon' and reply.status == D.INCARNATION_STALE:
            # R0's authenticator rejects an already fenced credential before
            # G runs. This is an own-fence AUTH notification, not a G settlement
            # refusal. Preserve L2's uniform REFUSED_AUTH stop (M4/PC4).
            return dict(status=int(D.REFUSED_AUTH), body=reply.body)
        out = dict(status=int(reply.status), body=reply.body)
        reason = int(getattr(reply, 'refusal_reason', 0))
        if reason:
            out['refusal_reason'] = reason
        return out

    def close(self):
        if self.fleet is not None:
            self.fleet.close()


_UNKNOWN_COMMIT_RESOLVE_TRANSIENTS = (
    D.UNKNOWN_COMMIT,
    D.PENDING,
    D.RETRY_UNAVAILABLE,
    D.RETRY_NOT_LEADER,
    D.RELAY_BUSY,
    D.HEAD_STALE,
    D.HEAD_BELOW_FLOOR,
    D.REFUSED_DEADLINE,
)
_UNKNOWN_COMMIT_RESIGN_MAX = 4


def _unknown_commit_resolve_max_attempts() -> int:
    raw = os.environ.get('MESH_UNKNOWN_COMMIT_RESOLVE_MAX_ATTEMPTS', '').strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 6


def _unknown_commit_resolve_budget_s(submit_budget_s: float) -> float:
    raw = os.environ.get('MESH_UNKNOWN_COMMIT_RESOLVE_BUDGET_S', '').strip()
    if raw:
        try:
            return max(0.05, float(raw))
        except ValueError:
            pass
    return max(float(submit_budget_s) * 2.0, 20.0)


class RankGrantTransport(GrpcGrantTransport):
    """GrpcGrantTransport-compatible RPC signer proxy; ranks hold no private key."""
    # A transport made without the constructor's arguments has no wait: a grant refused for
    # authorization ends at once (the base behaviour).
    _stale_proof_wait_s, _stale_proof_pause_s, _stale_proof_fenced = 0.0, 2.0, None

    def __init__(self, request, *, submit_budget_s=0, deadline_request=None, cpu_issue=False, query_budget_s=0, native_input=False,
                 stale_proof_wait_s=0.0, stale_proof_pause_s=2.0, stale_proof_fenced=None):
        self._request = request
        # 0: a grant refused for authorization ends at once (the base behaviour).
        self._stale_proof_wait_s, self._stale_proof_pause_s = float(stale_proof_wait_s), float(stale_proof_pause_s)
        # Asked at the first refusal and every fifth repeat: a fence the supervisor holds ends the wait.
        self._stale_proof_fenced = stale_proof_fenced
        self._deadline_request = deadline_request
        self._submit_budget_s = submit_budget_s
        self._cpu_issue, self._query_budget_s = cpu_issue, query_budget_s
        self._native_input = bool(native_input)
        # Initialise G's complete interface. No signing credential lives here:
        # D forwards the body to the existing supervisor incarnation signer.
        def invoke(method, req):
            from mesh.runtime.backbone import dyn_pb2 as pb
            from mesh.wire import cbor
            result = request(method, cbor.decode(req.body))
            return pb.StatusReply(
                status=result['status'],
                body=cbor.encode(result['body']),
                refusal_reason=int(result.get('refusal_reason', 0)),
            )
        super().__init__(GrantProxyChannel(invoke), lambda method, raw: b'')

    def __call__(self, method, body):
        reply = self._call_once(method, body)
        if (self._stale_proof_wait_s <= 0 or method not in ('Issue', 'Complete')
                or reply.status != D.REFUSED_AUTH):
            return reply
        # Sealed outage.relay_loss_wait_s: a NEW request refused for authorization. While the relays refuse
        # this learner (its session lapsed and none of its heartbeats has been accepted again) the
        # supervisor answers a grant request with REFUSED_AUTH: its own view request was refused before
        # anything was sent, or the grants leader refused the stale session proof and applied nothing. The
        # same request is asked again, as the re-ask of a request in flight below always was. A REPLAY
        # answer to it (the relay used up the sequence number when it refused) has released the envelope
        # in _call_once; the next ask carries a new one.
        started, alarmed_at, asks = time.monotonic(), None, 0
        what = f'grant {method}'
        while reply.status in (D.REFUSED_AUTH, D.REPLAY):
            now = time.monotonic()
            if reply.status == D.REFUSED_AUTH:
                if self._stale_proof_fenced is not None and asks % 5 == 0 and self._stale_proof_fenced():
                    print(f'relay_loss_AUTH_FENCED waiting_for={what!r}: the supervisor holds a fence or a '
                          f'revocation of this incarnation; not waited for', flush=True)
                    return reply
                if now - started >= self._stale_proof_wait_s:
                    print(f'relay_loss_GAVE_UP waited_s={now - started:.0f} bound_s={self._stale_proof_wait_s:.0f} '
                          f'status={reply.status.name} waiting_for={what!r}', flush=True)
                    return reply
                if alarmed_at is None or now - alarmed_at >= 60.0:
                    alarmed_at = now
                    print(f'relay_loss_ALARM the relays refuse this learner for_s={now - started:.0f} '
                          f'status={reply.status.name} waiting_for={what!r} asking again every '
                          f'{self._stale_proof_pause_s:.0f} s for up to {self._stale_proof_wait_s:.0f} s', flush=True)
            elif now - started >= self._stale_proof_wait_s:
                return reply
            asks += 1
            time.sleep(self._stale_proof_pause_s)
            reply = self._call_once(method, body)
        print(f'relay_loss_CLEARED waited_s={time.monotonic() - started:.0f} last_status=REFUSED_AUTH '
              f'waiting_for={what!r}', flush=True)
        return reply

    def _call_once(self, method, body):
        try:
            require(method in ('Issue', 'Complete', 'Abandon'))
            deadline = time.monotonic()+self._submit_budget_s if self._submit_budget_s > 0 else None
            def submit():
                result = self._deadline_request(method, body, deadline=deadline) if self._deadline_request else self._request(method, body)
                require(isinstance(result, dict) and 'status' in result
                        and isinstance(result.get('body'), dict), D.REFUSED_BINDING)
                status = parse_status(result['status'])
                if status in READ_TRANSIENTS:
                    raise DynError(status)
                return result
            # CPU delivery owns subsequent attempts. A second MAC request in
            # this call's final instants can arrive expired and close every
            # rank RPC, including an unrelated permission observation. Keep
            # one original MAC attempt and preserve the exact pending body.
            # Pre-send rank-bridge REFUSED_LIMIT (slot saturation before seq/wire write)
            # is safe to retry within the same bounded deadline.
            result = (
                _retry_rank_bridge_slot_limit(submit, deadline=deadline, budget_s=self._submit_budget_s)
                if self._cpu_issue and method in ('Issue', 'Complete')
                else _retry_read(submit, self._submit_budget_s, channel_errors=True,
                    deadline=deadline, late_status=D.UNKNOWN_COMMIT)
            )
            from mesh.wire.status import parse_refusal_reason
            reply = Reply(
                parse_status(result['status']),
                result['body'],
                refusal_reason=parse_refusal_reason(int(result.get('refusal_reason', 0))),
            )
            if reply.status == D.REPLAY:
                # C-RC2-25 / provider r5: a completed 16 releases this envelope;
                # the same logical request next time must get a fresh sequence.
                self.acknowledge(method, body)
            return reply
        except DynError as exc:
            if exc.status == D.UNKNOWN_COMMIT:
                raise
            return Reply(exc.status, {}, refusal_reason=exc.refusal_reason)
        except Exception:
            return Reply(D.REFUSED_BINDING, {})

    def issue_many(self, requests):
        """Submit multiple consecutive Issue RPCs concurrently so relay IssueBatcher coalesces them."""
        def _issue_one(body):
            try:
                return self('Issue', body)
            except DynError as exc:
                return Reply(exc.status, {}, refusal_reason=exc.refusal_reason)
        if not requests:
            return []
        if len(requests) == 1:
            return [_issue_one(requests[0])]
        with ThreadPoolExecutor(max_workers=min(4, len(requests)), thread_name_prefix='rank-issue') as pool:
            futures = [pool.submit(copy_context().run, _issue_one, body) for body in requests]
            return [future.result() for future in futures]

    def complete_many(self, reports):
        # T-3: a partial lost reply belongs only to that report, in input order.
        def complete(body):
            try:
                return self('Complete', body)
            except DynError as exc:
                return Reply(exc.status, {}, refusal_reason=exc.refusal_reason)
        if not reports:
            return []
        with ThreadPoolExecutor(max_workers=min(4, len(reports)), thread_name_prefix='rank-report') as pool:
            # Each Complete is part of the caller's original numerical dispatch.
            futures = [pool.submit(copy_context().run, complete, body) for body in reports]
            return [future.result() for future in futures]

    @staticmethod
    def _grant_identity_label(method, body):
        if method == 'Issue':
            return f"seq={body.get('request_seq')}"
        return f"{str(body.get('range_id', ''))[:12]}:{body.get('part')}"

    def _resolve_via_leader(self, method, body):
        """Re-ask the current grants leader with the SAME idempotency identity.

        Used after UNKNOWN_COMMIT when the committed receipt is not yet in the
        accepted control head: an already-applied request returns
        IDEMPOTENT_REPLAY with its exact original result, and an unapplied
        request is applied once via DataAuthority's etcd op/q CAS.
        """
        identity = self._grant_identity_label(method, body)
        max_attempts = _unknown_commit_resolve_max_attempts()
        budget_s = _unknown_commit_resolve_budget_s(self._submit_budget_s)
        started = time.monotonic()
        overall_end = started + budget_s
        backoff = 0.05
        resigns = 0
        last_status = D.UNKNOWN_COMMIT
        last_detail = ''
        attempts_done = 0
        stale_proof_end = None
        _log.warning(
            'GRANT_UNKNOWN_COMMIT_RESOLVE_START method=%s identity=%s max_attempts=%d budget_s=%.2f',
            method, identity, max_attempts, budget_s,
        )
        for attempt in range(1, max_attempts + 1):
            remaining = overall_end - time.monotonic()
            if remaining <= 0:
                break
            if attempt > 1 and self._submit_budget_s > 0 and remaining < self._submit_budget_s:
                break
            attempts_done = attempt
            call_budget = self._submit_budget_s if self._submit_budget_s > 0 else remaining

            def call(call_budget=call_budget):
                call_end = time.monotonic() + call_budget
                out = _retry_rank_bridge_slot_limit(
                    lambda call_end=call_end: (
                        self._deadline_request(method, body, deadline=call_end)
                        if self._deadline_request
                        else self._request(method, body)
                    ),
                    deadline=call_end,
                    budget_s=call_budget,
                )
                if (self._stale_proof_wait_s > 0 and isinstance(out, dict) and 'status' in out
                        and parse_status(out['status']) == D.REFUSED_AUTH):
                    # The leader's refusal arrives as a reply; the wait below handles both forms.
                    raise DynError(D.REFUSED_AUTH, 'UNKNOWN_COMMIT resolved to REFUSED_AUTH', origin='remote')
                return out

            refused = None
            try:
                result = call()
            except DynError as caught:
                refused = caught
            if refused is not None and refused.status == D.REFUSED_AUTH and self._stale_proof_wait_s > 0:
                # Sealed outage.relay_loss_wait_s (RELAY_DEATH.md): a relay that was started again inside
                # the learner's session lease knows no session of it until the supervisor's next
                # heartbeat, and refuses the proof the request carries. The same request (same
                # idempotency identity) is asked again for a bounded time before the refusal counts.
                if stale_proof_end is None:
                    stale_proof_end = time.monotonic() + self._stale_proof_wait_s
                    _log.warning(
                        'GRANT_REFUSED_AUTH_WAITING method=%s identity=%s: asking again for up to %.0f s '
                        '(a relay restart leaves the session proof stale until the next heartbeat)',
                        method, identity, self._stale_proof_wait_s)
                stale_proof_asks = 0
                while (refused is not None and refused.status == D.REFUSED_AUTH
                       and time.monotonic() < stale_proof_end):
                    if self._stale_proof_fenced is not None and stale_proof_asks % 5 == 0 and self._stale_proof_fenced():
                        _log.warning('GRANT_REFUSED_AUTH_FENCED method=%s identity=%s: the supervisor holds a fence '
                                     'or a revocation of this incarnation; not waited for', method, identity)
                        break
                    stale_proof_asks += 1
                    time.sleep(self._stale_proof_pause_s)
                    try:
                        result = call()
                        refused = None
                        _log.warning('GRANT_REFUSED_AUTH_CLEARED method=%s identity=%s waited_s=%.1f',
                                     method, identity, self._stale_proof_wait_s - (stale_proof_end - time.monotonic()))
                    except DynError as caught:
                        refused = caught
            if refused is not None:
                exc = refused
                last_status = exc.status
                last_detail = str(exc)
                if exc.status == D.REPLAY:
                    if resigns < _UNKNOWN_COMMIT_RESIGN_MAX:
                        resigns += 1
                        self.acknowledge(method, body)
                        continue
                    break
                if exc.status not in _UNKNOWN_COMMIT_RESOLVE_TRANSIENTS:
                    _log.warning(
                        'GRANT_UNKNOWN_COMMIT_RESOLVED method=%s identity=%s via=leader_refusal status=%s attempts=%d elapsed_s=%.3f',
                        method, identity, exc.status.name, attempt, time.monotonic() - started,
                    )
                    raise exc
                if attempt < max_attempts:
                    sleep_s = min(backoff, max(0.0, overall_end - time.monotonic()))
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    backoff = min(1.0, backoff * 2.0)
                continue
            require(
                isinstance(result, dict) and 'status' in result and isinstance(result.get('body'), dict),
                D.REFUSED_BINDING,
            )
            status = parse_status(result['status'])
            last_status = status
            last_detail = ''
            if status in (D.OK, D.IDEMPOTENT_REPLAY):
                _log.warning(
                    'GRANT_UNKNOWN_COMMIT_RESOLVED method=%s identity=%s via=leader status=%s attempts=%d elapsed_s=%.3f',
                    method, identity, status.name, attempt, time.monotonic() - started,
                )
                return Reply(status, result['body'])
            if status == D.REPLAY:
                if resigns < _UNKNOWN_COMMIT_RESIGN_MAX:
                    resigns += 1
                    self.acknowledge(method, body)
                    continue
                break
            if status not in _UNKNOWN_COMMIT_RESOLVE_TRANSIENTS:
                from mesh.wire.status import parse_refusal_reason
                reason = parse_refusal_reason(int(result.get('refusal_reason', 0)))
                _log.warning(
                    'GRANT_UNKNOWN_COMMIT_RESOLVED method=%s identity=%s via=leader_refusal status=%s reason=%s attempts=%d elapsed_s=%.3f',
                    method, identity, status.name, reason.name, attempt, time.monotonic() - started,
                )
                raise DynError(
                    status,
                    f'UNKNOWN_COMMIT resolved to {status.name}',
                    origin='remote',
                    refusal_reason=reason,
                )
            if attempt < max_attempts:
                sleep_s = min(backoff, max(0.0, overall_end - time.monotonic()))
                if sleep_s > 0:
                    time.sleep(sleep_s)
                backoff = min(1.0, backoff * 2.0)
        elapsed = time.monotonic() - started
        _log.error(
            'GRANT_UNKNOWN_COMMIT_EXHAUSTED method=%s identity=%s attempts=%d elapsed_s=%.3f status=%s detail=%s',
            method, identity, attempts_done, elapsed, last_status.name, last_detail[:160],
        )
        raise DynError(
            D.UNKNOWN_COMMIT,
            f'UNKNOWN_COMMIT resolution exhausted after {attempts_done} attempts (last_status={last_status.name})',
        )

    def resolve_issue(self, body):
        require(self._cpu_issue and self._query_budget_s > 0, D.REFUSED_POLICY)
        deadline = time.monotonic() + self._query_budget_s
        try:
            result = _retry_rank_bridge_slot_limit(
                lambda: (self._deadline_request('IssueReceipt', body, deadline=deadline)
                    if self._deadline_request else self._request('IssueReceipt', body)),
                deadline=deadline,
                budget_s=self._query_budget_s,
            )
            return Reply(D.OK, result)
        except DynError as exc:
            if getattr(self, '_native_input', False) and exc.status in (D.RETRY_UNAVAILABLE, D.HEAD_STALE, D.HEAD_BELOW_FLOOR):
                return self._resolve_via_leader('Issue', body)
            raise

    def resolve_complete(self, body):
        require(self._cpu_issue and self._query_budget_s > 0, D.REFUSED_POLICY)
        deadline = time.monotonic() + self._query_budget_s
        try:
            result = _retry_rank_bridge_slot_limit(
                lambda: (self._deadline_request('CompleteReceipt', body, deadline=deadline)
                    if self._deadline_request else self._request('CompleteReceipt', body)),
                deadline=deadline,
                budget_s=self._query_budget_s,
            )
        except DynError as exc:
            if getattr(self, '_native_input', False) and exc.status in (D.RETRY_UNAVAILABLE, D.HEAD_STALE, D.HEAD_BELOW_FLOOR):
                return self._resolve_via_leader('Complete', body)
            raise
        require(type(result) is dict and set(result) ==
            {'range_id', 'part', 'payload_hash', 'source_head_cid', 'receipt'}
            and (result['range_id'], result['part']) == (body['range_id'], body['part'])
            and result['payload_hash'] == T.payload_hash(body) and ids.is_cid(result['source_head_cid']), D.REFUSED_RECEIPT)
        receipt = S.OPERATION_RECEIPT.decode(result['receipt'])
        require(receipt['q'] == T.q_key('complete', body['range_id'], body['part'])
            and receipt['payload_hash'] == T.payload_hash(body) and receipt['result'] == 'OK', D.REFUSED_RECEIPT)
        return Reply(D.IDEMPOTENT_REPLAY, {})

    def acknowledge(self, method, body):
        deadline = time.monotonic()+self._submit_budget_s if self._submit_budget_s > 0 else None
        def call():
            args = ('Acknowledge', dict(method=method, body=body))
            return self._deadline_request(*args, deadline=deadline) if self._deadline_request else self._request(*args)
        # The supervisor can already have removed the delivery record and signed wrapper.
        _retry_read(call, self._submit_budget_s, channel_errors=True, deadline=deadline,
                    late_status=D.UNKNOWN_COMMIT)


class RankDataProvider:
    """Callable installed with L2._set_dyn_data_seam_provider(provider).

    inputs_type MUST be L2._DynDataSeamInputs and member_table_type MUST be
    L2._DynMemberTable; control_key is a public key or
    resolver authenticated by D/L1's root trust. request is D's authenticated,
    bounded, correlated request/reply callable, never an untrusted rank env URL.
    """
    def __init__(self, request, *, inputs_type, member_table_type, control_key, corpus_source=False, deadline_request=None,cancel=None):
        self.request, self.inputs_type, self.control_key = request, inputs_type, control_key
        self.member_table_type = member_table_type
        self.corpus_source = corpus_source
        self.deadline_request = deadline_request
        self.cancel = cancel

    def __call__(self):
        try:
            return self._build_inputs()
        except DynError:
            raise
        except Exception:
            raise DynError(D.REFUSED_BINDING, 'provider construction failed') from None

    def _call(self, op, body, deadline=None):
        if self.deadline_request is not None:
            return self.deadline_request(op, body, deadline=deadline)
        return self.request(op, body)

    def _build_inputs(self):
        delivery = self._call('Describe', {})
        raw = delivery['run_object_env']
        require(ids.cid(raw) == delivery['run_object_cid'], D.REFUSED_DIGEST)
        ro = S.RUN_OBJECTS.validate(envelope.verify('run-object', raw, self.control_key).body)
        if ro['v'] == 2:
            policy = S.POLICY_COPIES.decode(delivery['policy'])
            S.validate_policy_binding(policy, ro, raw)
        # Schema-optional, but required by G's sealed client-side lead bounds.
        # Refuse an incomplete dynamic run; never invent unsigned defaults.
        require(all(k in ro for k in ('lead_fleet_tokens', 'lead_young_tokens',
                                     'lead_young_inc_tokens')), D.REFUSED_BINDING)
        from mesh.control import learner_tier as _LT, open_admission as _OA, validator_set as _validator_set
        # sealed validator rotation only: the links the supervisor handed over, each verified from the sealed
        # set, BEFORE this process judges the learner's own admission record
        _validator_set.take_delivered_links(ro, delivery)
        if not delivery['join_reply_env'] and _LT.is_enabled(ro) and delivery.get('learner_proof'):
            proof_doc = cbor.decode(delivery['learner_proof'])
            admit_raw = bytes(proof_doc['admission_record_bytes'])
            admit_body = _OA.verify_admission_record(
                admit_raw,
                run_object=ro,
                participant_id=delivery['participant_id'],
                incarnation=delivery['incarnation'],
            )
            require(
                admit_body['participant_id'] == delivery['participant_id']
                and len(delivery['composer_ids']) == ro['rank_count'],
                D.WRONG_INCARNATION,
            )
        else:
            join = envelope.verify('join-reply', delivery['join_reply_env'], self.control_key).body
            require(all(join[k] == ro[k] for k in S.binding_of(ro))
                    and (join['participant_id'], join['incarnation']) ==
                        (delivery['participant_id'], delivery['incarnation'])
                    and delivery['composer_ids'] == list(range(join['composer_base'],
                        join['composer_base']+join['composer_count'])), D.WRONG_INCARNATION)
        if 'canon_corpus' in ro:
            from mesh.data.canon_authority_state import CanonManifestStore
            manifest = CanonManifestStore(delivery['manifest_env'], self.control_key, ro, require_initial_pin=True)
            member_table = None
        else:
            manifest = CorpusManifest(delivery['manifest_env'], self.control_key)
            require(manifest.cid == ro['corpus_manifest_cid']
                    and all(manifest.body[k] == ro[k] for k in S.binding_of(ro)), D.WRONG_RUN)
            # K-10 / B3.9.7: verify and bind before installing ANY rank inputs.
            # Preserve B3.9.7's signature/schema/binding statuses from the seam.
            # No unsigned table or local coordinates may replace a missing record.
            signed_table = delivery.get('member_table_env')
            require(isinstance(signed_table, bytes), D.REFUSED_BINDING, 'sealed member table absent')
            try:
                member_table = self.member_table_type(signed_table, self.control_key)
                member_table.bind(manifest, ro)
                require(envelope.open_envelope(signed_table)['signer_key_id'] ==
                        envelope.open_envelope(delivery['manifest_env'])['signer_key_id'], D.REFUSED_BINDING)
            except (ValueError, TypeError, KeyError):
                raise DynError(D.REFUSED_BINDING, 'invalid sealed corpus member table') from None
        require(ids.is_hex64(delivery['participant_id']) and type(delivery['incarnation']) is int
                and delivery['incarnation'] > 0
                and len(delivery['composer_ids']) == ro['rank_count'], D.WRONG_INCARNATION)
        # [DECISION] S1's closed RunObject schema has no token-indexed phase/mix
        # table. No such switches are declared in S1: unsupported_thresholds=().
        # A future schema addition must derive them here before those runs start.
        read_budget = ro['limits']['rpc_query_deadline_ms']/1000
        cpu_end=None
        if 'cpu_execution' in ro:
            subject=next((s for s in ro['cpu_execution']['subjects']
                if s['participant_id'] == delivery['participant_id']),None)
            require(subject is not None,D.REFUSED_AUTH)
            measurement=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
                subject['measurement'],subject['node_pubkey']).body_bytes)
            require(S.binding_of(measurement) == S.binding_of(ro)
                and measurement['participant_id'] == delivery['participant_id'],D.REFUSED_BINDING)
            cpu_end=measurement['expiry_unix_ms']
        relay_loss_wait_s=_sealed_relay_loss_wait_s(ro)
        # Sealed wait only: whether the supervisor itself holds a fence or revocation of this incarnation.
        # Asked with the budget of every other read: a shorter deadline that ran out would close the channel.
        known_fenced=_supervisor_fence_probe(
            lambda:self._call('Fence',{},time.monotonic()+read_budget))
        def authorization_read(observe):
            if cpu_end is None and relay_loss_wait_s is not None:
                return _read_through_relay_loss(observe,read_budget,relay_loss_wait_s,cancel=self.cancel,
                                                fenced=known_fenced)
            if cpu_end is None:
                deadline=time.monotonic()+read_budget
                return _retry_read(lambda:observe(deadline),read_budget,channel_errors=True,deadline=deadline)
            while True:
                require(self.cancel is None or not self.cancel.is_set(),D.RETRY_UNAVAILABLE,'rank cancelled')
                remaining=(cpu_end-time.time_ns()//1_000_000)/1000
                require(remaining > 0,D.REFUSED_DEADLINE,'original CPU measurement expired')
                # Each is a complete independent read, under the unchanged
                # signed lifetime. No mutation/signature/deadline is renewed,
                # and these polls earn no numerical or watchdog progress.
                deadline=time.monotonic()+min(read_budget,remaining)
                try:return observe(deadline)
                except DynError as exc:
                    if exc.status not in _effective_read_transients() and not _is_rank_bridge_slot_limit(exc):raise
                    if self.cancel is not None:self.cancel.wait(.05)
                    else:time.sleep(.05)
        def read(op, body):
            if cpu_end is None and relay_loss_wait_s is not None:
                # Sealed outage.relay_loss_wait_s: the same read, held through REFUSED_AUTH only.
                return _hold_through_auth_refusal(lambda:read_once(op,body),relay_loss_wait_s,
                    fenced=known_fenced,cancel=self.cancel,what=op)
            return read_once(op,body)
        def read_once(op, body):
            if op == 'Clock' and cpu_end is not None:
                return authorization_read(lambda deadline:self._call(op,body,deadline))
            deadline = time.monotonic()+read_budget
            if op in ('Range','Source') and 'cpu_execution' in ro:
                # CPU's durable positive Issue owns delivery retries. Sending
                # another MAC request in the tail of this same query budget
                # can arrive already expired and kill the entire channel.
                return self._call(op,body,deadline)
            return _retry_read(lambda: self._call(op, body, deadline), read_budget,
                               channel_errors=True, deadline=deadline)
        def fence_source():
            def observe(deadline):
                result = self._call('Fence', {}, deadline)
                revoke_id = result['revoke_id']
                require(revoke_id is None or ids.is_hex32(revoke_id), D.REFUSED_BINDING)
                status = parse_status(result['status'])
                if status != D.OK and not (status == D.REFUSED_AUTH and revoke_id is not None):
                    raise DynError(status, origin='remote')
                return revoke_id
            return authorization_read(observe)
        perm_state = [None]
        def permission_source():
            if perm_state[0] is None:
                def observe(deadline):
                    result = self._call('Permission', {}, deadline)
                    reason = result['reason']
                    if isinstance(reason, (tuple, list)):
                        require(len(reason) == 2 and reason[0] in ('hold', 'withdraw')
                                and isinstance(reason[1], str), D.REFUSED_BINDING)
                        reason = tuple(reason)
                    else:
                        require(reason is None or isinstance(reason, str), D.REFUSED_BINDING)
                    return reason
                reason = authorization_read(observe)
                if isinstance(reason, tuple) and reason[0] == 'hold':
                    return reason  # P-2: holds and read failures are never latched
                perm_state[0] = reason
            return perm_state[0]
        extra = dict(corpus_source=lambda cid, count: read('Source', dict(cid=cid, token_count=count))['raw']) if self.corpus_source else {}
        import dataclasses as _dc
        if _dc.is_dataclass(self.inputs_type):
            fnames = {f.name for f in _dc.fields(self.inputs_type)}
            if 'composer_ids' in fnames:
                extra['composer_ids'] = tuple(int(c) for c in delivery['composer_ids'])
            if 'canon_corpus' in ro:
                if 'sign_canon_http' in fnames:
                    _sign_lock = threading.Lock()
                    def _sign_canon_http(method, path):
                        if canon_sign_serialize_enabled():
                            with _sign_lock:
                                return read('SignCanonHttp', dict(method=method, path=path))['headers']
                        return read('SignCanonHttp', dict(method=method, path=path))['headers']
                    extra['sign_canon_http'] = _sign_canon_http
                if 'control_pubkey' in fnames:
                    extra['control_pubkey'] = self.control_key
        inputs = self.inputs_type(
            participant_id=delivery['participant_id'], incarnation=delivery['incarnation'],
            run_object=ro, manifest=manifest, member_table=member_table,
            transport=_RankGrantCalls(RankGrantTransport(self.request,
                submit_budget_s=ro['limits']['rpc_submit_deadline_ms']/1000,
                deadline_request=self.deadline_request, cpu_issue=cpu_end is not None or
                    'native_input_completion' in ro, query_budget_s=read_budget,
                native_input='native_input_completion' in ro,
                # Sealed with the relay-loss wait: the time a stale session proof is waited out.
                stale_proof_wait_s=float(relay_loss_wait_s) if relay_loss_wait_s is not None else 0.0,
                stale_proof_fenced=known_fenced if relay_loss_wait_s is not None else None)),
            lookup_range=lambda rid: read('Range', dict(range_id=rid)),
            clock_source=lambda: read('Clock', {}),
            fence_source=fence_source,
            permission_source=permission_source,
            unsupported_thresholds=(), **extra)
        self._attach_permission_bundle(
            inputs,
            call_fn=self._call,
            authorization_read=authorization_read,
            permission_state=perm_state,
        )
        return inputs

    @staticmethod
    def _attach_permission_bundle(inputs, *, call_fn, authorization_read, permission_state=None):
        """Attach a single-IPC Permission+Fence+Clock bundle onto ``inputs``.

        Executes the exact same three authorization checks on the supervisor in
        one IPC round-trip. Falls back transparently to the three separate
        callables if any source was monkeypatched or if the server does not
        implement ``PermissionCheck`` (``RECORD_REJECTED``).
        """
        latched = permission_state if permission_state is not None else [None]
        orig_sources = (inputs.permission_source, inputs.fence_source, inputs.clock_source)

        def bundle():
            if latched[0] is not None:
                raise DynError(D.REFUSED_STATE, 'training held or withdrawn')

            def observe(deadline):
                return call_fn('PermissionCheck', {}, deadline)

            try:
                result = authorization_read(observe)
            except DynError as exc:
                if exc.status == D.RECORD_REJECTED:
                    reason = inputs.permission_source()
                    require(reason is None, D.REFUSED_STATE, 'training held or withdrawn')
                    require(inputs.fence_source() is None, D.REFUSED_AUTH, 'incarnation fenced')
                    return inputs.clock_source()
                raise
            require(type(result) is dict and 'fence_status' in result, D.REFUSED_BINDING)
            reason = result.get('reason')
            if isinstance(reason, (tuple, list)):
                require(len(reason) == 2 and reason[0] in ('hold', 'withdraw')
                        and isinstance(reason[1], str), D.REFUSED_BINDING)
                reason = tuple(reason)
            else:
                require(reason is None or isinstance(reason, str), D.REFUSED_BINDING)
            if reason is not None:
                if not (isinstance(reason, tuple) and reason[0] == 'hold'):
                    latched[0] = reason
                raise DynError(D.REFUSED_STATE, 'training held or withdrawn')
            revoke_id = result.get('revoke_id')
            require(revoke_id is None or ids.is_hex32(revoke_id), D.REFUSED_BINDING)
            fence_status = parse_status(result['fence_status'])
            if fence_status != D.OK and not (fence_status == D.REFUSED_AUTH and revoke_id is not None):
                raise DynError(fence_status, origin='remote')
            require(revoke_id is None, D.REFUSED_AUTH, 'incarnation fenced')
            clock = result.get('clock')
            require(type(clock) is dict, D.REFUSED_BINDING)
            return clock

        object.__setattr__(inputs, '_permission_bundle_sources', orig_sources)
        object.__setattr__(inputs, '_permission_bundle', bundle)
        return inputs


class _RankGrantCalls:
    """T-3 single-call interface; the trainer owns its bounded Complete pool.

    RankGrantTransport also supports direct batch callers. The v1 provider uses
    singles, including the raised UNKNOWN_COMMIT path qualified by PC7.
    """
    def __init__(self, transport):
        self._transport = transport

    def __call__(self, method, body):
        return self._transport(method, body)

    def acknowledge(self, method, body):
        return self._transport.acknowledge(method, body)

    def prepare_dispatch(self, method, body):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        transport = self._transport
        require(transport._cpu_issue and transport._submit_budget_s > 0, D.REFUSED_POLICY)
        return dict(method=method, raw=cbor.encode(body), boot=OwnerRpcJournal._boot_identity(),
                    end_ns=time.monotonic_ns()+int(transport._submit_budget_s*1e9))

    def dispatch(self, ticket, *, recovering):
        transport = self._transport
        # Recovery can query a previously claimed effect after expiry. Only
        # the sender's recorded end can authorize the first dispatch.
        try:
            if transport._deadline_request is None:
                result = transport._request('CpuGrantDispatch', ticket)
            else:
                call_end = time.monotonic() + transport._submit_budget_s
                result = transport._deadline_request('CpuGrantDispatch', ticket, deadline=call_end)
        except DynError as exc:
            if (
                exc.status == D.REFUSED_LIMIT
                and getattr(exc, 'origin', 'local') == 'bridge_limit'
                and _rank_bridge_retry_limit_enabled()
            ):
                raise DynError(
                    D.RETRY_UNAVAILABLE,
                    'rank bridge slot limit before dispatch send',
                    origin='bridge_limit',
                ) from exc
            raise
        if result == dict(receipt_only=True):
            if not recovering:
                raise DynError(D.UNKNOWN_COMMIT)
            resolve = self.resolve_issue if ticket['method'] == 'Issue' else self.resolve_complete
            return resolve(cbor.decode(ticket['raw']))
        if result == dict(expired=True):
            raise DynError(D.REFUSED_DEADLINE, 'original unsent CPU dispatch expired')
        from mesh.wire.status import parse_refusal_reason
        require(type(result) is dict and {'status', 'body'} <= set(result) <= {'status', 'body', 'refusal_reason'}
                and type(result['body']) is dict, D.REFUSED_BINDING)
        return Reply(
            parse_status(result['status']),
            result['body'],
            refusal_reason=parse_refusal_reason(int(result.get('refusal_reason', 0))),
        )

    def issue_many(self, requests):
        return self._transport.issue_many(requests)

    def resolve_issue(self,body):
        return self._transport.resolve_issue(body)

    def resolve_complete(self,body):
        return self._transport.resolve_complete(body)
