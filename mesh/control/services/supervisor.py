"""Read-only session observation and holder loss latch (A3, A7, A9).

The members leader alone performs T-04/T-09 and session KeepAlive. This service
observes committed sessions; it does not duplicate the members liveness clock.
Opening and T-46.G are OpeningService in opening.py. This module stays read-only.
"""

from __future__ import annotations

import threading
import time

from mesh.control import members as M
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


class SessionLossGuard:
    """A3-05: FROZEN is terminal for this process's incarnation.

    observe accepts a linearizable SessionRecord Row, never a signed heartbeat
    or watch event. No receipt can extend freshness here. The caller must rejoin
    with a new process/incarnation after loss. Wall time includes SIGSTOP and
    suspend; backwards discontinuity fails closed (A2-08/A9 clock ownership).
    """

    def __init__(
        self, participant_id, incarnation, *, max_skew, clock=None, freeze=None
    ):
        self.pid, self.inc = participant_id, incarnation
        if type(max_skew) is not int or max_skew < 0:
            raise ValueError("sealed nonnegative max_skew required")
        self.max_skew = max_skew
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.freeze = freeze or (lambda: None)
        self.state = "FROZEN"
        self._started = self._lost = False
        self._until = self._seq = self._lease = 0
        self._revision = 0
        self._source = None
        self._term = None
        self._last_clock = self.clock()
        self._lock = threading.RLock()

    def _check(self):
        now = self.clock()
        if now < self._last_clock or (self._started and now >= self._until):
            self._lose()
        self._last_clock = now
        return now

    def _lose(self):
        if not self._lost:
            self._lost = True
            self.state = "FROZEN"
            self.freeze()

    def observe(self, row):
        """Relay-local only: consume a linearizable members session Row."""
        with self._lock:
            now = self._check()  # check the OLD horizon before accepting a new report
            if self._lost:
                return False
            if row is None or self._source not in (None, "row"):
                self._lose()
                return False
            value = M.SESSION_RECORD.decode(row.value)
            if (
                value["participant_id"] != self.pid
                or value["incarnation"] != self.inc
                or not row.lease
                or row.lease != int(value["lease_id"])
                or value["fresh_until"] - self.max_skew <= now
                or (self._started and row.lease != self._lease)
            ):
                self._lose()
                return False
            if self._started and (
                row.mod_revision <= self._revision
                or value["heartbeat_seq"] <= self._seq
            ):
                return self.state == "LIVE"  # replay does not refresh the horizon
            self._until, self._seq, self._lease = (
                value["fresh_until"] - self.max_skew,
                value["heartbeat_seq"],
                row.lease,
            )
            self._revision = row.mod_revision
            self._started = True
            self._source = "row"
            self.state = "LIVE"
            return True

    def observe_view(self, entry, head_seq, *, valid_until_ms):
        """Holder seam for L3, with no control store or watches in the holder.

        entry is the COMPLETE verified TrainerView body returned by
        participant.session.verify_with_keeper (not a Heartbeat reply).
        head_seq is its accepted signed head's seq; valid_until_ms is the
        B4.6 head horizon used by ViewPoller / D's authenticated rank delivery.
        The caller must verify that delivery before invoking this seam; this
        method does not authenticate arbitrary dictionaries. Absence/withdrawal
        is entry=None. L3 calls require_live before owner work and supplies a
        local freeze callback that stops/discards it. New heads cannot thaw it.
        """
        with self._lock:
            now = self._check()
            if self._lost:
                return False
            term = entry.get("participant_term") if isinstance(entry, dict) else None
            if (
                self._source not in (None, "view")
                or not isinstance(term, dict)
                or entry.get("participant_id") != self.pid
                or term.get("participant_id") != self.pid
                or term.get("incarnation") != self.inc
                or term.get("status") != "live"
                or "fence" in entry
                or type(head_seq) is not int
                or head_seq < 0
                or entry.get("head_seq") != head_seq
                or type(valid_until_ms) is not int
                or valid_until_ms - self.max_skew <= now
                or (self._started and term.get("participant_term") != self._term)
            ):
                self._lose()
                return False
            if self._started and head_seq <= self._revision:
                return self.state == "LIVE"
            self._until = valid_until_ms - self.max_skew
            self._revision, self._term = head_seq, term["participant_term"]
            self._source, self._started, self.state = "view", True, "LIVE"
            return True

    def require_live(self):
        with self._lock:
            self._check()
            if self.state != "LIVE":
                raise DynError(
                    D.REFUSED_FROZEN, "participant session lost; rejoin required"
                )


class Supervisor:
    """Read-only observer; R0 alone owns the services/0 supervisor election.

    Consumers register local SessionLossGuards. Reads are members-local cuts;
    they do not authorize any services or ownership effect across partitions.
    """

    def __init__(self, store, partition, binding, guards=()):
        self.store, self.p, self.binding = (
            store,
            partition,
            binding,
        )
        self.guards = tuple(guards)

    def reconcile(self):
        p = S.Partition(self.p.run_id, "members")
        if not self.guards:
            return []
        r = T.read(
            self.store, p, ["lineage", *(S.rest("sess", g.pid) for g in self.guards)]
        )
        if r.decoded("lineage", S.LINEAGE_BINDING) != self.binding:
            raise DynError(D.WRONG_RUN)
        for guard in self.guards:
            guard.observe(r.get(S.rest("sess", guard.pid)))
        return []


class SupervisorService:
    """Periodic linearizable reader. Never acquires, renews or releases a lease."""

    def __init__(self, store, partition, binding, run_object, *, guards=()):
        self.observer = Supervisor(store, partition, binding, guards)
        self.ro = run_object
        self.state = "FROZEN"
        self.last_outcome = None
        self._stop = threading.Event()
        self._thread = None

    def tick(self):
        try:
            self.observer.reconcile()
            self.state = "OBSERVING"
            self.last_outcome = T.Outcome(D.OK)
        except Exception as exc:  # noqa: BLE001 - observer must survive dependency loss
            self.state = "FROZEN"
            self.last_outcome = T.Outcome(
                getattr(exc, "status", D.RETRY_UNAVAILABLE), detail=str(exc)
            )
        return self.last_outcome

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="j-session-observer", daemon=True
        )
        self._thread.start()

    def _run(self):
        # A9 cadence-row ask: the contract has no observer cadence row yet.
        # Keep the sealed N-29/N-30 intervals pending that ruling; this reader
        # introduces no authority timeout or liveness horizon.
        while not self._stop.is_set():
            out = self.tick()
            interval = self.ro["limits"][
                "cas_retry_min_ms" if out.ok else "store_retry_min_ms"
            ]
            self._stop.wait(interval / 1000)

    def stop(self):
        self._stop.set()
        from mesh.control.services import join_worker
        join_worker(self._thread, deadline=time.monotonic() +
            self.ro["limits"]["rpc_query_deadline_ms"] / 1000)
        self.state = "FROZEN"
