"""Join live causal readers to the controller's ORIGINAL owned process tree.

The caller must run in the verified installed runtime and retain the actual
production session's OwnedProcesses registry and donor Popen in this process.
No child verdict, reconstructed PID handle, signer or clock override is input.
This supplies the baseline completion; the three whole-run controls remain
separate requirements and the exported transcript continues to say so.
"""
import math
from pathlib import Path
import subprocess
import time

from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_collect import CausalCollector, ParticipantEvidence
from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
from ops.qual.dyn_fin.causal_completion import bind, write
from ops.qual.dyn_fin.causal_grant_probe import GrantProbe, drain_recipient
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.causal_process_exit import ProcessExitObserver


class CausalSession:
    """Poll before donor exit; retain only same-process verified observations.

    Construct this as soon as the real session exposes its live donor handle.
    close() stops readers and releases observation handles; actor teardown
    remains the original session owner's responsibility, never a proof here.
    """
    @classmethod
    def from_production(cls, session, *, directory):
        """Attach to the actual owning table, using only public subject keys.

        Paths select evidence transport; every consumer independently checks
        its signed run/subject/source. Neither PIDs nor caller verdict flags
        can replace the original Popen objects and their live registrations.
        """
        from ops.fleet.test_environment import ProcessTable
        from ops.qual.dyn_fin.m1 import OwnedProcesses
        require(type(session) is dict and type(session.get('processes')) is ProcessTable
            and type(session['processes'].tracker) is OwnedProcesses, D.REFUSED_AUTH)
        table = session['processes']
        handles = session.get('handles')
        require(type(handles) is dict and type(handles.get('participants')) is list
            and len(handles['participants']) == 2
            and all(type(p) is subprocess.Popen for p in handles['participants']), D.REFUSED_AUTH)
        end = session.get('deadline')
        require(type(end) in (int, float) and math.isfinite(end)
            and 0 < end-time.monotonic() <= 600, D.REFUSED_DEADLINE)
        budget = ReadBudget(end)
        directory = Path(directory).absolute()
        oracle = external_oracle(directory/'run')
        require(oracle.run['execution_profile'] in ('cpu', 'sim')
            and 'cpu_execution' in oracle.run and 'cpu_ownership' in oracle.run, D.REFUSED_POLICY)
        subjects = {s['participant_id']: s['node_pubkey'] for s in oracle.run['cpu_execution']['subjects']}
        participants, procs, volumes = {}, {}, {}
        for i, label in enumerate(('participant', 'participant-1')):
            proc = handles['participants'][i]
            records = [r for r in table.records if r['role'] == f'participant-{i}']
            with budget.locked(table.tracker._lock):
                registered = table.tracker.direct_handle(proc)
                require(len(records) == 1 and records[0]['proc'] is proc
                    and table.tracker._procs.get(proc.pid) is proc and registered is not None
                    and registered.child is proc and registered.is_running()
                    and proc.poll() is None, D.REFUSED_AUTH)
            pub = read_bytes(directory/'keys'/(label+'.pub'), 32)
            require(len(pub) == 32 and subjects.get(ids.participant_id(pub)) == pub, D.REFUSED_AUTH)
            pid = ids.participant_id(pub)
            require(pid not in participants, D.REFUSED_AUTH)
            volume = directory/label
            participants[pid] = ParticipantEvidence(volume/'dyn/owner-rpc-1.sqlite', volume/'dyn/cpu-causal')
            procs[pid], volumes[pid] = proc, volume
        require(set(participants) == set(subjects), D.REFUSED_AUTH)
        donor = oracle.run['cpu_ownership']['initial_holder']
        remaining = end-time.monotonic()
        require(0 < remaining <= 600, D.REFUSED_DEADLINE)
        observer = cls(registry=table.tracker, donor=procs[donor], run_dir=directory/'run',
            participants=participants, final=volumes[donor]/'dyn/cpu-drain-exit.cbor', timeout_s=remaining)
        # Construction must not restart the harness's absolute resource clock.
        observer.collector.deadline = min(observer.collector.deadline, end)
        if time.monotonic() >= end:
            observer.close()
            require(False, D.REFUSED_DEADLINE)
        return observer

    def __init__(self, *, registry, donor, run_dir, participants, final, timeout_s):
        require(type(timeout_s) in (int, float) and math.isfinite(timeout_s)
            and 0 < timeout_s <= 600, D.REFUSED_DEADLINE)
        # Original ownership registration and ancestry observation are part
        # of this allocation, including their mutex waits. Native authority
        # readers retain their own unchanged signed query caps within it.
        end = time.monotonic()+timeout_s
        self.exits = ProcessExitObserver(registry, donor, deadline=end)
        self.started = self.closed = False
        self.completed = None
        try:
            self.collector = CausalCollector(run_dir=run_dir, participants=participants,
                final=final, timeout_s=max(0, end-time.monotonic()))
            self.collector.deadline = min(end, self.collector.deadline)
            self.probe = GrantProbe(run_dir=run_dir)
            self.collector.owner.issue_probe = self.probe
            require(self.probe.oracle.run_env == self.collector.oracle.run_env
                and self.probe.oracle.anchors == self.collector.oracle.anchors, D.WRONG_RUN)
            self.target_journal = participants[self.collector.target].journal
            self.donor_journal = participants[self.collector.donor].journal
            ReadBudget(end).check()
        except BaseException:
            self.exits.close()
            raise

    def __enter__(self):
        require(not self.started and not self.closed, D.REFUSED_STATE)
        try:
            self.collector.__enter__()
        except BaseException:
            self.close()
            raise
        self.started = True
        return self

    def close(self):
        self.closed = True
        try:
            self.collector.close()
        finally:
            self.exits.close()

    def __exit__(self, *exc):
        self.close()

    def poll(self):
        """Return new component events and, only when bound, CompletedCausal."""
        require(self.started and not self.closed, D.REFUSED_STATE)
        require(time.monotonic() < self.collector.deadline, D.REFUSED_DEADLINE)
        if self.completed is not None:
            return (), self.completed
        # Continue real ancestry observation even when a journal is absent.
        # A verifier refusal or failed/forced actor exit remains terminal.
        try:
            self.exits.poll(deadline=self.collector.deadline, cancel=self.collector.stop)
        except JournalPending:
            pass
        events, collected = self.collector.poll()
        if collected is None:
            return events, None
        departure = collected.facts['departure']
        try:
            exited = self.exits.bind(departure,
                deadline=self.collector.deadline, cancel=self.collector.stop)
        except JournalPending:
            return events, None
        # The adopter supplies NEW original signed native requests during its
        # terminal wait. Never refresh old transcript timestamps or substitute
        # a later source for any earlier immutable causal observation.
        end = min(self.collector.deadline, time.monotonic()
            + self.probe.oracle.run['limits']['rpc_query_deadline_ms']/1000)
        with cbor.decoding_scope():
            denied = self.probe.retained_current(self.donor_journal, self.target_journal,
                observer_id=self.collector.target, departed=departure, deadline=end)
            self.completed = bind(collected, exited, denied)
        return events, self.completed

    def write(self, out):
        require(self.started and not self.closed and self.completed is not None, D.REFUSED_STATE)
        return write(out, self.completed)
