"""Leader-elected G service with prompt grants-local fence settlement."""
from __future__ import annotations

import logging
import os
import threading
from time import monotonic

from mesh.control import learner_tier as _LT, members as M, schema as S, txn as T
from mesh.control.client import StoreUnavailable, StoreError, AmbiguousCommit
from mesh.control.services import ElectedAuthority, revoke_lead, finish_election_retirement
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D
from .grants import DataAuthority

log = logging.getLogger(__name__)


def _dynamic_fleet_enabled(ro) -> bool:
    return isinstance(ro, dict) and (bool(ro.get('open_admission')) or _LT.is_enabled(ro))


class DataService(ElectedAuthority):
    """The relay owns the supplied A1 Election and its certified candidate guards.

    start/stop are E0 lifecycle hooks. authority is None until a live election is
    held. Every mutation still compares E(data), even during a leadership race.
    """
    def __init__(self, election, run_object, manifest, *, throughput, clock=None,
                 retention_guard=None, retention_election=None, poll_s=0.05, fence_poll_s=1.0, maintenance_s=1.0,
                 candidate_check=None, supported_run_versions=(1,), cpu_execution=None,idle_poll_s=None,
                 native_execution=None, learner_verifier=None,
                 shard_rank_delay_s: float = 0.0, other_shard_held_fn=None, bootstrap_fn=None,
                 shard_acquire_lock=None, other_shard_defer_s: float = 6.0,
                 shard_balance=None, shard_id=None, capacity_poll=None):
        self.election = election
        # Sealed relay_tier_policy.relay_capacity only (mesh.control.relay_capacity.shard_poll); None: nothing.
        self._capacity_poll = capacity_poll
        self._occupied_tick = False
        self.ro, self.manifest, self.throughput = run_object, manifest, throughput
        self.clock, self.retention_guard, self.poll_s = clock, retention_guard, poll_s
        self.retention_election = retention_election
        self.lead = self.authority = None
        self._retention_lead = None
        self._retention_nonce = os.urandom(16).hex()
        self.candidate_check = candidate_check
        self.supported_run_versions = supported_run_versions
        self.cpu_execution = cpu_execution
        self.native_execution = native_execution
        self.learner_verifier = learner_verifier
        self.idle_poll_s=poll_s if idle_poll_s is None else idle_poll_s
        if idle_poll_s is not None and not poll_s<=self.idle_poll_s<=min(fence_poll_s,maintenance_s):
            raise ValueError('idle poll must preserve the fence and maintenance intervals')
        self._idle_tick=False
        self._nonce = os.urandom(16).hex()
        self._acquisition_pending = False
        self._lock = threading.RLock()
        self.state = 'FROZEN'
        self.last_outcome = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self.fence_poll_s, self.maintenance_s = fence_poll_s, maintenance_s
        self._dynamic_fleet = _dynamic_fleet_enabled(run_object)
        if self._dynamic_fleet:
            if idle_poll_s is None:
                self.idle_poll_s = max(self.idle_poll_s, 0.5)
            # Keep terminal archival cadence fast enough to stay ahead of 8-grant
            # request-index windows at 1,000+ learners (avoiding REFUSED_LIMIT at ~t=210s).
            self._effective_maintenance_s = max(float(maintenance_s), 1.0)
        else:
            self._effective_maintenance_s = float(maintenance_s)
        self._heads_defer_since = None
        self._shard_rank_delay_s = max(0.0, float(shard_rank_delay_s))
        self._other_shard_held_fn = other_shard_held_fn
        self._other_shard_defer_s = max(0.0, float(other_shard_defer_s))
        self._shard_acquire_lock = shard_acquire_lock
        self._bootstrap_fn = bootstrap_fn
        self._bootstrapped = bootstrap_fn is None
        self._shard_defer_since = None
        self._other_shard_defer_since = None
        # Sealed relay_tier_policy.grant_shard_balance only (mesh.control.services.shard_balance); None: nothing.
        self._balance = shard_balance
        self._shard_id = shard_id
        self._seen_leader = False
        self._vacant_since = None
        self._vacancy_delay = 0.0
        self._vacancy_led = 0
        self._shed_at = None
        self._next_fence_poll = self._next_maintenance = 0
        self._settled_fences = set()
        self.fence_failures = {}  # revoke_id -> cumulative failed settlement attempts

    def grants_changed(self, revision, changes):
        prefix = self.election.p.key('fence/')
        if any(row is not None and key.startswith(prefix) for key, row in changes):
            self._wake.set()

    def tick(self):
        with self._lock:
            if self._wake.is_set():
                # The watch schedules a quorum scan. Clear before reading, so
                # a later fence can also wake the worker during this tick.
                self._wake.clear()
                self._next_fence_poll = 0
            self._idle_tick=False
            self._occupied_tick = False
            try:
                if self._stop.is_set():
                    self.authority = None
                    return T.Outcome(D.RETRY_NOT_LEADER)
                self.last_outcome = self._tick()
                if self._stop.is_set():
                    self.authority = None
                self.state = 'LEADER' if self.authority is not None else 'FROZEN'
                return self.last_outcome
            except (StoreUnavailable, StoreError, AmbiguousCommit, DynError, T.Refuse) as exc:
                self.authority = None
                self.state = 'FROZEN'
                self.last_outcome = T.Outcome(getattr(exc, 'status', D.RETRY_UNAVAILABLE), detail=str(exc))
                return self.last_outcome
            except Exception as exc:
                self.authority = None
                self.state = 'FROZEN'
                log.exception('G dependency failed; freezing authority')
                self.last_outcome = T.Outcome(D.RETRY_UNAVAILABLE, detail=str(exc))
                return self.last_outcome

    def _tick(self):
        worked=self.lead is None or self.authority is None
        if self.lead is None and not self._acquisition_pending:
            current = getattr(self.election, 'current', None)
            if current is not None and current()[0] is not None:
                # No effect is possible while another generation owns E(data).
                # Defer before queueing the expensive live trust cut. A free
                # election still runs EVERY original candidate guard below;
                # an ambiguous acquire must resolve its ORIGINAL nonce first.
                self._heads_defer_since = None
                self._seen_leader = True
                self._vacant_since = None
                self.authority = None
                self._occupied_tick = True
                return T.Outcome(D.RETRY_NOT_LEADER, detail='data election is occupied')
            if self._dynamic_fleet:
                heads_state = self._heads_leader_state()
                if heads_state == 'local':
                    now_m = monotonic()
                    if self._heads_defer_since is None:
                        self._heads_defer_since = now_m
                    if now_m - self._heads_defer_since < 3.0:
                        self.authority = None
                        return T.Outcome(
                            D.RETRY_NOT_LEADER,
                            detail='deferring data election while local relay holds heads leader',
                        )
                elif heads_state == 'absent':
                    now_m = monotonic()
                    if self._heads_defer_since is None:
                        self._heads_defer_since = now_m
                    if now_m - self._heads_defer_since < 1.5:
                        self.authority = None
                        return T.Outcome(
                            D.RETRY_NOT_LEADER,
                            detail='waiting briefly for heads election before acquiring data leader',
                        )
                else:
                    self._heads_defer_since = None
                if self._balance is not None and self._seen_leader:
                    # A shard that had a leader is vacant: the relay that leads the fewest asks first.
                    now_m = monotonic()
                    led_now = self._balance.led_count()
                    if self._vacant_since is None or led_now != self._vacancy_led:
                        # (again when this relay took another shard meanwhile: it now leads one more)
                        if self._vacant_since is None:
                            self._vacant_since = now_m
                        self._vacancy_led = led_now
                        self._vacancy_delay = self._balance.acquire_delay(self._shard_id)
                    if now_m - self._vacant_since < self._vacancy_delay:
                        self.authority = None
                        return T.Outcome(
                            D.RETRY_NOT_LEADER,
                            detail='deferring a vacant grant shard to a relay that leads fewer shards',
                        )
                elif self._other_shard_held_fn is not None and self._other_shard_held_fn():
                    now_m = monotonic()
                    if self._other_shard_defer_since is None:
                        self._other_shard_defer_since = now_m
                    if now_m - self._other_shard_defer_since < max(15.0, self._other_shard_defer_s):
                        self.authority = None
                        return T.Outcome(
                            D.RETRY_NOT_LEADER,
                            detail='deferring secondary grant shard while local relay already leads another shard',
                        )
                else:
                    self._other_shard_defer_since = None
                    if self._shard_rank_delay_s > 0.0:
                        now_m = monotonic()
                        if self._shard_defer_since is None:
                            self._shard_defer_since = now_m
                        if now_m - self._shard_defer_since < self._shard_rank_delay_s:
                            self.authority = None
                            return T.Outcome(
                                D.RETRY_NOT_LEADER,
                                detail='deferring non-preferred grant shard for balanced relay placement',
                            )
                    else:
                        self._shard_defer_since = None
            if not self._bootstrapped and self._bootstrap_fn is not None:
                self._bootstrap_fn()
                self._bootstrapped = True
        if self.candidate_check is not None:
            try:
                self.candidate_check()
            except Exception:
                self.authority = None
                self._retire_retention()
                lead = self.lead
                if lead is not None:
                    try:
                        revoke_lead(self.election, lead)
                        out = finish_election_retirement(self.election, lead)
                        if not out.ok:
                            raise DynError(out.status, out.detail)
                    finally:
                        lead.keeper.stop(revoke=True)
                    self.lead = None
                raise
        if self.lead is not None:
            _, current = self.election.current()
            if self.lead.lost or current != self.lead.guard:
                self._retire_retention()
                revoke_lead(self.election, self.lead)
                out = finish_election_retirement(self.election, self.lead)
                if not out.ok:
                    raise DynError(out.status, out.detail)
                self.lead = self.authority = None
        if self._balance is not None and self.lead is not None and not self.lead.lost:
            handed = self._hand_over_tick()
            if handed is not None:
                return handed
        if self.lead is None or self.lead.lost:
            acq_lock = self._shard_acquire_lock
            if acq_lock is not None and not acq_lock.acquire(blocking=False):
                return T.Outcome(
                    D.RETRY_NOT_LEADER,
                    detail='another grant shard acquisition is in progress on this relay',
                )
            try:
                if (
                    acq_lock is not None
                    and self._other_shard_held_fn is not None
                    and not (self._balance is not None and self._seen_leader)
                    and self._other_shard_held_fn()
                ):
                    now_m = monotonic()
                    if self._other_shard_defer_since is None:
                        self._other_shard_defer_since = now_m
                    if now_m - self._other_shard_defer_since < max(15.0, self._other_shard_defer_s):
                        self.authority = None
                        return T.Outcome(
                            D.RETRY_NOT_LEADER,
                            detail='deferring secondary grant shard while local relay already leads another shard',
                        )
                worked=True
                self.authority = None
                self.election.expire()
                out, lead = self.election.acquire(nonce=self._nonce)
                self._acquisition_pending = out.status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE)
                if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
                    self._nonce = os.urandom(16).hex()
                if not out.ok or lead is None:
                    return out
                self.lead = lead
            finally:
                if acq_lock is not None:
                    acq_lock.release()
            if self._stop.is_set():
                lead.keeper.stop(revoke=True)
                return T.Outcome(D.RETRY_NOT_LEADER)
            self.authority = DataAuthority(self.election.store, self.election.p,
                self.election.binding, lead.guard, self.ro, self.manifest,
                throughput=self.throughput, clock=self.clock, retention_guard=self._active_retention_guard(),
                supported_run_versions=self.supported_run_versions, cpu_execution=self.cpu_execution,
                native_execution=self.native_execution, learner_verifier=self.learner_verifier)
        elif self.authority is None:
            if self._stop.is_set():
                return T.Outcome(D.RETRY_NOT_LEADER)
            self.authority = DataAuthority(self.election.store, self.election.p,
                self.election.binding, self.lead.guard, self.ro, self.manifest,
                throughput=self.throughput, clock=self.clock, retention_guard=self._active_retention_guard(),
                supported_run_versions=self.supported_run_versions, cpu_execution=self.cpu_execution,
                native_execution=self.native_execution, learner_verifier=self.learner_verifier)
        now = monotonic()
        failure = None
        rows = []
        if now >= self._next_fence_poll:
            rows, _ = self.election.store.range_prefix(self.election.p.key('fence/'))
            self._next_fence_poll = now + self.fence_poll_s
            live = {M.FENCE_RECORD.decode(row.value)['revoke_id'] for row in rows}
            self._settled_fences.intersection_update(live)
            self.fence_failures = {rid: n for rid, n in self.fence_failures.items() if rid in live}
            if self.authority is not None and self.authority.learner_verifier is not None:
                try:
                    reclaimed = self.authority.reclaim_departed_learners()
                    if reclaimed:
                        worked = True
                except Exception:
                    log.exception('G two-tier departed-learner reclaim tick failed')
        for row in rows:
            fence = M.FENCE_RECORD.decode(row.value)
            if not self.authority._owns_participant(fence['participant_id']):
                continue
            if fence['revoke_id'] in self._settled_fences:
                continue
            done = S.rest('abandon-complete', fence['revoke_id'])
            if self.election.store.get(self.election.p.key(done))[0] is None:
                worked=True
                out = self.authority.settle(fence['participant_id'], fence['incarnation'], fence['revoke_id'])
                if not out.ok:
                    log.error('G fence settlement refused: %s %s', out.status.name, out.detail)
                    rid = fence['revoke_id']
                    self.fence_failures[rid] = self.fence_failures.get(rid, 0)+1
                    failure = failure or out
                    continue
            self._settled_fences.add(fence['revoke_id'])
        if self.retention_election is not None and now >= self._next_maintenance:
            self._ensure_retention_lead()
        active_retention = self._active_retention_guard()
        if self.authority is not None:
            self.authority.retention_guard = active_retention
        if active_retention is not None and now >= self._next_maintenance:
            pending_cnt = (
                len(getattr(self.authority, '_maintenance_pending', ()))
                + len(getattr(self.authority, '_two_tier_retire_queue', ()))
            )
            two_tier_on = bool(self.authority is not None and self.authority._two_tier_enabled())
            if two_tier_on and pending_cnt >= 3:
                drain_budget = 0.35
                next_interval = 0.5
            else:
                drain_budget = 0.25 if two_tier_on else (0.8 if self._dynamic_fleet else (self.maintenance_s / 2))
                next_interval = self._effective_maintenance_s
            self._next_maintenance = now + next_interval
            for out in self.authority.maintain(drain_s=drain_budget):
                worked=True
                if not out.ok:
                    log.error('G retention refused: %s %s', out.status.name, out.detail)
                    failure = failure or out
            rem_cnt = (
                len(getattr(self.authority, '_maintenance_pending', ()))
                + len(getattr(self.authority, '_two_tier_retire_queue', ()))
            )
            if two_tier_on and rem_cnt >= 3:
                self._next_maintenance = min(self._next_maintenance, now + 0.5)
        self._idle_tick=failure is None and not worked
        return failure

    def _hand_over_tick(self):
        """Sealed grant_shard_balance only: hand this shard over when the relay leads more than its share.

        Two steps over several ticks. First the authority is withdrawn: new requests for the shard are
        answered RETRY_NOT_LEADER, requests admitted before keep the authority object they hold and
        commit under its unchanged leader guard. Once they are answered (or the bounded drain is over)
        the election is released by its leader (T-56.R), the same transaction a stopping relay uses.
        Returns an outcome while a hand-over is under way, else None.
        """
        balance = self._balance
        if self._shed_at is None:
            if self.authority is None or not balance.should_shed(self._shard_id):
                return None
            self._shed_at = monotonic()
            balance.begin_drain(self._shard_id)
            self.authority = None
            log.warning('GRANT_SHARD_HAND_OVER_BEGINS shard=%s: no new requests admitted', self._shard_id)
            return T.Outcome(D.RETRY_NOT_LEADER, detail='handing a grant shard over: draining')
        if not balance.drained(self._shard_id):
            return T.Outcome(D.RETRY_NOT_LEADER, detail='handing a grant shard over: draining')
        lead = self.lead
        self._retire_retention()
        out = finish_election_retirement(self.election, lead)
        try:
            lead.keeper.stop(revoke=True)
        except Exception:
            pass
        self.lead = self.authority = None
        self._shed_at = None
        self._seen_leader = True
        self._vacant_since = None
        balance.shed_released(self._shard_id, out.ok)
        return T.Outcome(D.RETRY_NOT_LEADER, detail='grant shard handed over')

    def _heads_leader_state(self) -> str:
        """Return 'local' if this relay holds services/0 heads leader, 'absent' if none, else 'other'.

        Used strictly as a bounded anti-affinity hint under dynamic fleets so the heavy
        HEAD_PUBLISH (pxp2p export/import/accept) loop does not co-locate on the same
        Python process as the grants leader when peer relays are available.
        """
        local_peer = getattr(self.election, 'peer_id', None) or getattr(self.election, 'principal_peer_id', None)
        if not isinstance(local_peer, (bytes, bytearray)) or not local_peer:
            return 'other'
        try:
            sp = S.Partition(self.election.binding['run_id'], 'services')
            hkey = sp.key(S.svc_key('heads', sp))
            row, _ = self.election.store.get(hkey)
            if row is None or int(getattr(row, 'lease', 0) or 0) <= 0:
                return 'absent'
            rec = cbor.decode(row.value)
            if isinstance(rec, dict) and bytes(rec.get('principal_peer_id') or b'') == bytes(local_peer):
                return 'local'
            return 'other'
        except Exception:
            return 'other'

    def _local_relay_holds_heads_leader(self) -> bool:
        return self._heads_leader_state() == 'local'

    def _active_retention_guard(self):
        if self._retention_lead is not None and not self._retention_lead.lost:
            return self._retention_lead.guard
        return self.retention_guard

    def _retire_retention(self):
        lead = self._retention_lead
        if lead is None or self.retention_election is None:
            self._retention_lead = None
            return
        try:
            revoke_lead(self.retention_election, lead)
            finish_election_retirement(self.retention_election, lead)
        except Exception:
            pass
        finally:
            try:
                lead.keeper.stop(revoke=True)
            except Exception:
                pass
            self._retention_lead = None

    def _ensure_retention_lead(self):
        if self.retention_election is None or self._stop.is_set():
            return
        if self._retention_lead is not None:
            _, current = self.retention_election.current()
            if self._retention_lead.lost or current != self._retention_lead.guard:
                self._retire_retention()
        if self._retention_lead is None:
            current_fn = getattr(self.retention_election, 'current', None)
            if current_fn is not None and current_fn()[0] is not None:
                return
            self.retention_election.expire()
            out, rlead = self.retention_election.acquire(nonce=self._retention_nonce)
            if out.status not in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE):
                self._retention_nonce = os.urandom(16).hex()
            if out.ok and rlead is not None:
                if self._stop.is_set():
                    rlead.keeper.stop(revoke=True)
                else:
                    self._retention_lead = rlead

    def start(self):
        if self._stop.is_set():
            raise RuntimeError("stopped service cannot be restarted")
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='data-authority', daemon=True)
        self._thread.start()

    def _run(self):
        from contextlib import nullcontext
        cancellation = getattr(self.election.store, "request_cancellation", lambda _: nullcontext())
        with cancellation(self._stop):
            self._run_until_stopped()

    def _run_until_stopped(self):
        while not self._stop.is_set():
            try:
                self.tick()
            except (StoreUnavailable, StoreError, DynError) as exc:
                with self._lock:
                    self.authority = None
                log.error('G data service unavailable: %s', exc)
            # A conclusive empty tick created no pending mutation. Actual
            # RPCs retain their full guards and do not wait on this worker.
            # Refusal, acquisition, settlement and maintenance attempts keep
            # the original cadence and identity; the next tick rechecks all
            # live candidate/lease/fence inputs after this cancellable wait.
            if not self._stop.is_set():
                self._wake.wait(self._next_wait_s())

    def _next_wait_s(self):
        base = self.idle_poll_s if self._idle_tick else self.poll_s
        poll = self._capacity_poll
        if poll is None:
            return base
        # Sealed relay_capacity only. A shard led by another relay: ask again after the sealed time.
        if self._occupied_tick and poll[0] is not None:
            return max(base, poll[0])
        # The leader with work in hand: sleep until the next gated piece of work is due (the fence scan, the
        # retention pass), at most the sealed time. Not while a hand-over is draining.
        if (poll[1] is not None and not self._idle_tick and self.lead is not None and self.authority is not None
                and self._shed_at is None and self.last_outcome is None):
            now = monotonic()
            due = [t - now for t in (self._next_fence_poll, self._next_maintenance) if t > now]
            return max(base, min([poll[1]] + due))
        return base

    def stop(self):
        from mesh.control.services import stop_elected_service
        try:
            stop_elected_service(self)
        finally:
            self._retire_retention()

    def issue_verification(self, request: bytes, *, deadline: float):
        with self._lock:
            authority = self.authority
            if authority is None:
                raise DynError(D.RETRY_NOT_LEADER)
            return authority.issue_verification(request, deadline=deadline)

    def complete_verification(self, work, result: bytes, *, deadline: float):
        with self._lock:
            authority = self.authority
            if authority is None:
                raise DynError(D.RETRY_NOT_LEADER)
            return authority.complete_verification(work, result, deadline=deadline)
