"""Current operator-order and exact held-block sources for CPU draining.

This is the read side of the lifecycle. It grants no retirement or clean leave:
those require the supervisor's actual rank reap and original members effects.
"""
from pathlib import Path
import time
import threading

from mesh.control import schema as S
from mesh.control.controls import ORDER
from mesh.runtime import fleet_cpu_state as C
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.cpu_handoff import require
from mesh.runtime.fleet_drain import FleetDrainProvider, DrainReplayJournal
from mesh.wire import cbor
from mesh.wire.status import DynStatus as D


class PulledOrder:
    """A delivery hint from the original verified current TrainerView.

    FleetDrainProvider independently compares these complete order bytes with
    the same accepted policy closure; this adapter makes no authority claim.
    """
    def __init__(self,learner):self.learner=learner

    def pulled_order_with_budget(self,budget):
        # Carry the enclosing accepted read into the original learner checks
        # even for a direct observer call, and restore its thread-local scope.
        # Older readers keep the per-call cancellation only in the wire scope;
        # neither it nor the accepted read's supervisor cancellation can be
        # replaced while crossing this adapter.
        deadline,cancel=self.learner._wire.request_context
        end=budget.deadline if deadline is None else min(deadline,budget.deadline)
        class HintCancel:
            def is_set(self):
                return bool((cancel is not None and cancel.is_set())
                    or (budget.cancel is not None and budget.cancel.is_set()))
        with self.learner._wire.scope(deadline=end,cancel=HintCancel()):
            return self.pulled_order()

    def pulled_order(self):
        learner=self.learner
        from mesh.runtime.committed_reads import ReadBudget as HintBudget
        deadline,cancel=learner._wire.request_context
        budget=HintBudget(float('inf') if deadline is None else deadline,cancel)
        learner._check()
        with budget.locked(learner._lock):
            view=learner.gate.view
            require(view is not None,D.HEAD_STALE)
            orders=cbor.decode(cbor.encode(view['orders']))
        budget.check()
        exact=[o for o in orders if (o['participant_id'],o['incarnation']) == (learner.pid,learner.inc)
            and o['action'] in ('drain','stop')]
        require(len(exact) <= 1,D.REFUSED_BINDING)
        if not exact:return None
        return learner.run_object['run_id'],ORDER.encode(exact[0])


class CpuDrainSources:
    def __init__(self,fleet,path):
        run=fleet.learner.run_object
        C.seal(run)
        require('cpu_ownership' in run,D.REFUSED_POLICY)
        require(fleet.journal.same_boot,D.UNKNOWN_COMMIT)
        require(callable(getattr(fleet.reads,'cut',None)),D.RETRY_UNAVAILABLE)
        self.fleet=fleet
        self._closed=False
        self._lock=threading.RLock()
        self.journal=DrainReplayJournal(Path(path))
        try:
            self.provider=FleetDrainProvider(fleet.reads,PulledOrder(fleet.learner),geometry=C.geometry(run),
                binding=S.binding_of(run),run_object=run,participant_id=fleet.learner.pid,incarnation=fleet.learner.inc,
                clock_ms=lambda:time.time_ns()//1_000_000,journal=self.journal)
        except BaseException:
            self.journal.close();raise

    def observe(self,*,deadline,cancel=None):
        budget=ReadBudget(deadline,cancel)
        with budget.locked(self._lock):
            require(not self._closed and not self.fleet._closed,D.REFUSED_STATE)
            require(self.fleet.journal.same_boot,D.UNKNOWN_COMMIT)
            require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
            result=self.provider.observe(deadline=deadline,cancel=cancel)
            budget.check()
            return result

    def drain_source(self):
        # TrainerControls' existing callback surface still consumes only actual
        # authenticated held blocks. An observation is never a departure bit.
        deadline=time.monotonic()+self.fleet.learner.run_object['limits']['rpc_query_deadline_ms']/1000
        observed=self.observe(deadline=deadline)
        return () if observed is None else observed.held_blocks

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed=True
                self.journal.close()
