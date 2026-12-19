"""Observe natural exit of a harness-owned root and its actual descendants.

Start while the registered supervisor is alive and poll throughout the run.
Kernel creation tokens and actual ancestry supply ownership, never a signed
PID list or a serialized success flag. This reader sends no signals. Like the
harness tracker, it cannot certify an unobserved daemon fork between scans.
The signed T03/T06/session proof remains a separate mandatory observation.
"""
from dataclasses import dataclass
import os
import subprocess
import time

from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_departure_journal import ObservedDeparture
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.m1 import OwnedProcesses, _ProcessHandle, _process_identity, _process_ancestry


@dataclass(frozen=True, init=False)
class ObservedOwnedExit:
    root_pid: int
    root_started: tuple
    descendants: tuple
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use ProcessExitObserver.poll')


@dataclass(frozen=True, init=False)
class ObservedDepartureExit:
    departure: object
    processes: object
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use ProcessExitObserver.bind')


def verify_declared_descendants(run, declared_pids, root_pid, descendants):
    declared = set(declared_pids)
    require(len(declared) == run['rank_count'] + 1 and root_pid not in declared
        and declared.issubset(descendants), D.REFUSED_AUTH,
        'the exit signature must name the rank and sidecar in the observed original owner tree')


class ProcessExitObserver:
    def __init__(self, registry, proc, *, deadline=None):
        require(type(registry) is OwnedProcesses and type(proc) is subprocess.Popen, D.REFUSED_AUTH)
        self.deadline = float('inf') if deadline is None else deadline
        budget = ReadBudget(self.deadline)
        with budget.locked(registry._lock):
            registered = registry.direct_handle(proc)
            require(registry._procs.get(proc.pid) is proc and registered is not None
                and registered.child is proc and registered.is_running(), D.REFUSED_AUTH,
                'original live harness registration required')
        require(proc.poll() is None and _process_identity(proc.pid)[0] == os.getpid(), D.REFUSED_AUTH)
        self.registry, self.proc = registry, proc
        self.root = _ProcessHandle(proc.pid, child=proc)
        self.children = {}
        self.observed = None
        self.closed = False
        try:
            # A separate waiter can reap the original between the live Popen
            # check and this independent kernel registration.
            require(self.root.started == registered.started, D.REFUSED_AUTH,
                    'exit observer must retain the registered process birth')
            self._snapshot()
            budget.check()
        except BaseException:
            self.close()
            raise

    def _snapshot(self):
        # An original sampled child can outlive/reparent away from the root.
        # Continue its actual ancestry observation while it is alive, or a
        # later visible grandchild could disappear from the closure proof.
        def remember(child):
            retained = self.children.setdefault((child.pid, child.started), child)
            if retained is not child:
                child.close()
            return retained

        children_of = None
        for parent in (self.root, *tuple(self.children.values())):
            if not parent.is_running(): continue
            if children_of is None: children_of = _process_ancestry()
            parent.observe_children(remember, children_of=children_of)
        # A bounded resource refusal cannot silently lose a previously seen
        # process or turn that process into evidence of a natural exit.
        require(len(self.children) <= 4096, D.REFUSED_LIMIT)

    def close(self):
        self.closed = True
        self.root.close()
        for handle in self.children.values(): handle.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()

    def poll(self, *, deadline=None, cancel=None):
        require(not self.closed, D.REFUSED_STATE)
        budget = ReadBudget(self.deadline if deadline is None else min(self.deadline, deadline), cancel)
        budget.check()
        require(not self.registry._stop.is_set(), D.REFUSED_STATE, 'owner cleanup started before exit observation')
        if self.observed is not None: return self.observed
        self._snapshot()
        with budget.locked(self.registry._lock):
            require(self.registry._procs.get(self.proc.pid) is self.proc
                and self.registry._probe_error is None, D.REFUSED_AUTH,
                'ownership must be observed before harness cleanup')
            require(not set(self.registry.forced_pids).intersection(
                {self.proc.pid, *(pid for pid, _ in self.children)}), D.REFUSED_STATE,
                'forced cleanup is not natural departure')
        code = self.proc.poll()
        # A kernel exit notification can precede waitpid's status. Poll the
        # original Popen even on systems where an unreaped zombie retains its
        # birth token. Keep the same observation deadline while either is pending.
        if code is None or self.root.is_running():
            raise JournalPending('original owned supervisor exit status pending')
        require(code == 0, D.REFUSED_STATE, f'original owned supervisor did not exit successfully (returncode={code})')
        for handle in self.children.values():
            if handle.is_running(): raise JournalPending('an observed original descendant still exists')
        # Reap the actual direct child; a PID number cannot supply a Popen.
        self.proc.wait(timeout=.1)
        # The owner's watcher also samples ancestry between our polls. Finish
        # any in-flight scan before taking its history for this root only.
        # A detached child is still owned under its original kernel birth token.
        with budget.locked(self.registry._snapshot_lock):
            require(self.registry._probe_error is None, D.REFUSED_AUTH)
            descendants = set(self.children)
            descendants.update(identity for identity, roots in self.registry._descendant_roots.items()
                if self.proc in roots)
            require(len(descendants) <= 4096, D.REFUSED_LIMIT)
            for pid, started in descendants - self.children.keys():
                budget.check()
                try:
                    handle = _ProcessHandle(pid)
                except ProcessLookupError:
                    continue
                if handle.started == started:
                    self.children[pid, started] = handle
                    raise JournalPending('a descendant sampled by the original owner still exists')
                handle.close()
            budget.check()
            # cleanup() marks the registry before its first graceful TERM.
            require(not self.registry._stop.is_set(), D.REFUSED_STATE, 'owner cleanup overlapped exit observation')
            observed = object.__new__(ObservedOwnedExit)
            for key, value in dict(root_pid=self.proc.pid, root_started=self.root.started,
                    descendants=tuple(sorted(descendants)), observed_ns=time.monotonic_ns()).items():
                object.__setattr__(observed, key, value)
        self.observed = observed
        return observed

    def bind(self, departure, *, deadline=None, cancel=None):
        require(type(departure) is ObservedDeparture, D.REFUSED_AUTH,
            'original same-process target T03/T06/session observation required')
        budget = ReadBudget(self.deadline if deadline is None else min(self.deadline, deadline), cancel)
        processes = self.poll(deadline=budget.deadline, cancel=cancel)
        run = departure.checked.run
        require(departure.donor_pid == run['cpu_ownership']['initial_holder'], D.REFUSED_AUTH)
        verify_declared_descendants(run, departure.declared_pids, processes.root_pid,
            (pid for pid, _ in processes.descendants))
        budget.check()
        observed = object.__new__(ObservedDepartureExit)
        for key, value in dict(departure=departure, processes=processes,
                observed_ns=time.monotonic_ns()).items(): object.__setattr__(observed, key, value)
        return observed
