"""Stop the real rank inside its ORIGINAL supervisor PID owner.

This joins actual fault actuation, passive original wire IO, numerical expiry,
new healthy-peer native IO and the original watchdog/reap observations. The
full signed-sixty-second process control still needs qualification. Local
JSON, a PID or an actor exit code cannot supply those observations.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from mesh.control import schema as S
from mesh.node_supervisor import supervisor as N
from mesh.node_supervisor.rank_bridge import RankBridge
from mesh.node_supervisor.status_codes import ConfigError
from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.m1 import _ProcessHandle, _process_identity


@dataclass(frozen=True, init=False)
class ObservedRankStop:
    proc: object
    started: tuple
    generation: int
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use RankStopFault.poll')


class RankStopFault:
    def __init__(self, *, run_dir):
        self.run_dir = Path(run_dir)
        self.oracle = external_oracle(run_dir)
        run = self.oracle.run
        require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
            and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2,
            D.REFUSED_POLICY)
        self.pid = run['cpu_ownership']['initial_holder']
        self.bridge = self.proc = self.handle = self.observed = None
        self.generation = None
        self.closed = False
        self.native_exports = 0
        self.heartbeats = None
        self.expiry_delay = self.liveness = None
        self.watchdog = None
        self.expiry = None

    def bind_bridge(self, bridge):
        require(not self.closed and self.bridge is None and type(bridge) is RankBridge, D.REFUSED_AUTH)
        learner = getattr(bridge.service, 'learner', None)
        require(learner is not None and (bridge.pid, bridge.inc) == (self.pid, 1)
            and (learner.pid, learner.inc) == (self.pid, 1)
            and S.RUN_OBJECTS.encode(learner.run_object) == S.RUN_OBJECTS.encode(self.oracle.run)
            and S.binding_of(bridge.binding) == S.binding_of(self.oracle.run), D.WRONG_RUN)
        learner._check()  # The ORIGINAL real admitted owner, never a flag/PID.
        self.bridge = bridge

    def bind_heartbeat(self, sink):
        from ops.qual.dyn_fin.causal_heartbeat_wire import HeartbeatWireObserver
        require(not self.closed and self.bridge is not None and self.heartbeats is None
            and sink is not None and sink is getattr(self.bridge.service.learner.session, 'sink', None), D.REFUSED_AUTH,
            'only the original admitted supervisor heartbeat sink may be observed')
        observer = HeartbeatWireObserver(run_dir=self.run_dir)
        require(observer.oracle.run_env == self.oracle.run_env
            and observer.oracle.anchors == self.oracle.anchors, D.WRONG_RUN)
        try: observer.bind_sink(sink)
        except BaseException:
            observer.close()
            raise
        self.heartbeats = observer
        from ops.qual.dyn_fin.control_heartbeat_delay import HeartbeatExpiryDelay
        from ops.qual.dyn_fin.causal_liveness import LivenessObserver
        self.expiry_delay = HeartbeatExpiryDelay(observer)
        self.liveness = LivenessObserver(run_dir=self.run_dir, participant_id=self.pid)

    def observe_rank(self, proc, rank, generation):
        require(not self.closed and self.proc is None and self.bridge is not None
            and type(proc) is subprocess.Popen and type(rank) is int and rank == 0
            and type(generation) is int and generation == self.bridge._generation == 1
            and proc.poll() is None and _process_identity(proc.pid)[0] == os.getpid(), D.REFUSED_AUTH)
        self.handle = _ProcessHandle(proc.pid, child=proc)
        self.proc, self.generation = proc, generation

    def poll(self):
        require(not self.closed and self.proc is not None and self.bridge is not None, D.REFUSED_STATE)
        if self.observed is not None: return self.observed  # Historical actuation only.
        require(self.bridge._generation == self.generation and self.proc.poll() is None
            and self.handle.is_running(), D.WRONG_INCARNATION)
        phase = self.bridge.opening_progress()
        if phase is None or phase['run_status'] in ('GENESIS', 'OPENING'):
            raise JournalPending('original rank has not observed TRAINING')
        require(phase['generation'] == self.generation and phase['run_status'] == 'TRAINING', D.REFUSED_STATE)
        self.bridge.service.learner._check()
        require(self.handle.send_signal(signal.SIGSTOP), D.REFUSED_STATE)
        # Observe the kernel's actual stop of this unreaped ORIGINAL child.
        # Popen.poll/wait share this lock; preserve any real exit status if
        # exit wins the race, and never turn that exit into a successful stop.
        end = time.monotonic()+2
        budget = ReadBudget(end, self.bridge.cancel)
        while True:
            with budget.locked(self.proc._waitpid_lock):
                require(self.proc.returncode is None, D.REFUSED_STATE)
                pid, status = os.waitpid(self.proc.pid, os.WNOHANG | os.WUNTRACED)
                if pid and not os.WIFSTOPPED(status):
                    self.proc._handle_exitstatus(status)
                    require(False, D.REFUSED_STATE, 'original rank exited before stop observation')
            if pid:
                require(os.WSTOPSIG(status) == signal.SIGSTOP, D.REFUSED_STATE)
                break
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            time.sleep(.01)
        budget.check()
        observed = object.__new__(ObservedRankStop)
        for key, value in dict(proc=self.proc, started=self.handle.started,
                generation=self.generation, observed_ns=time.monotonic_ns()).items():
            object.__setattr__(observed, key, value)
        self.observed = observed
        return observed

    def _check_stopped(self):
        require(not self.closed and type(self.observed) is ObservedRankStop
            and self.observed.proc is self.proc and self.bridge is not None, D.REFUSED_STATE)
        require(self.bridge._generation == self.generation and self.proc.poll() is None
            and self.handle.is_running(), D.WRONG_INCARNATION)
        require(self.handle.status() == 'T', D.REFUSED_STATE,
            'the original rank is no longer stopped')

    def observe_watchdog(self, observed):
        """Retain only the original owner's exact T_rank decision.

        A source event is local observation, not numerical-expiry authority.
        The latter still needs the independent signed refusal and healthy
        later native source; no exit code can replace either observation.
        """
        require(type(observed) is N.RankNumericalTimeout and self.watchdog is None,
            D.REFUSED_AUTH)
        self._check_stopped()
        require(observed.proc is self.proc and (observed.rank, observed.generation) ==
            (0, self.generation), D.WRONG_INCARNATION)
        phase = self.bridge.opening_progress()
        require(phase is not None and phase['run_status'] == 'TRAINING'
            and phase['generation'] == self.generation and phase['training_started_ns'] > 0,
            D.REFUSED_STATE)
        require(observed.timeout_ms == self.oracle.run['timing']['T_rank']
            and observed.progress_mark_ns >= int(phase['training_started_ns']/1e9*1e9)
            and self.observed.observed_ns <= observed.observed_ns <= time.monotonic_ns()
            and observed.observed_ns-observed.progress_mark_ns > observed.timeout_ms*1_000_000,
            D.REFUSED_DEADLINE)
        require(self.observed.observed_ns < observed.progress_mark_ns + observed.timeout_ms*1_000_000,
            D.REFUSED_DEADLINE, 'rank stop must precede the original numerical deadline')
        self.watchdog = observed

    def verify_reaped(self, code):
        """A real stop and generic rank exit cannot supply the watchdog cause."""
        require(not self.closed and self.observed is not None
            and type(self.watchdog) is N.RankNumericalTimeout
            and self.watchdog.proc is self.proc and self.watchdog.generation == self.generation,
            D.REFUSED_STATE, 'the original numerical watchdog decision was not observed')
        require(code == int(N.SupervisorExit.RANK_FAILED) and self.proc.poll() is not None
            and not self.handle.is_running(), D.REFUSED_STATE,
            'the original supervisor has not reaped its timed-out rank')

    def capture_native(self, *, deadline=None):
        """The original supervisor exports evidence while its rank is frozen.

        This is its existing read-only service entry, with the original live
        learner, signatures, native proofs, source/fence and query budget.
        No MAC rank request or numerical/protocol progress is fabricated.
        """
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        self._check_stopped()
        # The owner calls the SAME original service used by RankBridge. Its
        # authenticated learner and full export validators all run again;
        # only immutable byte work is shared within this one query.
        with cbor.decoding_scope():
            result = self.bridge.service.request('CpuCausalNativeExport', {},
                deadline=end, cancel=self.bridge.cancel)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        # A real resume can race this original source query. Its authentic
        # native bytes remain ordinary evidence; this control additionally
        # requires the original rank still stopped at the closing observation.
        self._check_stopped()
        self.native_exports += 1  # Diagnostic IO count; never progress/authority.
        if self.heartbeats is not None:
            self._arm_expiry_delay(result, end=end)
        return result

    def _arm_expiry_delay(self, result, *, end):
        """Join this exact original native export to an actual captured R1."""
        from mesh.control import members as M
        budget = ReadBudget(end, self.bridge.cancel)
        with budget.locked(self.bridge.service.fleet.journal.lock):
            row = self.bridge.service.fleet.journal.db.execute(
                'SELECT head_cid,raw FROM trainer_causal_native WHERE export_cid=?',
                (result['export_cid'],)).fetchone()
        require(row is not None and row[0] == result['head_cid']
            and len(row[1]) == result['byte_length'] and ids.cid(row[1]) == result['export_cid'],
            D.REFUSED_RECEIPT)
        with cbor.decoding_scope():
            checked = self.liveness.oracle.verify_attested(row[1], deadline=end)
            require(checked.head_cid == row[0], D.REFUSED_RECEIPT)
            session = M.SESSION_RECORD.decode(checked.row('members', '0', 'sess/'+self.pid,
                M.SESSION_RECORD))
            for wire in reversed(self.heartbeats.attempts):
                if wire.outcome_kind != 'reply' or not wire.reply.ok: continue
                attempt = self.heartbeats.verify(wire)
                if attempt.body['sequence'] != session['heartbeat_seq']: continue
                observed = self.liveness._from_checked(checked, row[1], wire.heartbeat,
                    observer_id=self.pid, end=end)
                budget.check()
                self.expiry_delay.arm(observed, deadline=end, cancel=budget.cancel)
                budget.check()
                return
        raise JournalPending('exact original native R1 has no captured successful wire yet')

    def retain_native(self, stop):
        """Continue fresh pure reads; every refused query grants no evidence."""
        interval = self.oracle.run['timing']['T_hb']/1000
        while not stop.is_set():
            try:
                self.capture_native()
            except JournalPending:
                pass  # A later pure native query may observe the original R1.
            except DynError as exc:
                if stop.is_set() or self.bridge.cancel.is_set():
                    return  # Original owning supervisor is unwinding.
                if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR,
                        D.HEAD_STALE, D.REFUSED_DEADLINE):
                    raise
                # A pure query can obtain a NEW original current source.
                # No pending effect, refused auth or mutation is repriced.
            stop.wait(interval)

    def observe_expiry(self, *, deadline=None):
        """Join ORIGINAL wire/delay, live peer source and numerical watchdog.

        Run after the owning supervisor reaped its rank and passive wire
        capture finished. This performs no heartbeat and cannot turn a
        generic refusal, process exit or local result flag into expiry.
        """
        from mesh.participant.rpc import multiaddr_hostport
        from ops.qual.dyn_fin.causal_check import read_bytes
        from ops.qual.dyn_fin.causal_rank_expiry import numerical_expiry
        from ops.qual.dyn_fin.causal_liveness import ObservedLiveness
        from ops.qual.dyn_fin.control_heartbeat_delay import ObservedHeartbeatDelay
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(type(self.observed) is ObservedRankStop and self.heartbeats is not None
            and self.heartbeats.closed and not self.heartbeats.errors
            and self.expiry_delay is not None, D.REFUSED_STATE)
        earlier = self.expiry_delay.reference
        require(type(earlier) is ObservedLiveness and earlier.participant_id == self.pid
            and earlier.checked.run_env == self.oracle.run_env
            and self.observed.observed_ns <= earlier.observed_ns, D.REFUSED_RECEIPT)
        attempts = self.heartbeats.attempts
        require(bool(attempts), D.REFUSED_RECEIPT)
        delay = self.expiry_delay.observed
        if delay is None:
            wire = attempts[-1]
        else:
            require(type(delay) is ObservedHeartbeatDelay, D.REFUSED_RECEIPT)
            selected = [row for row in attempts if
                (row.heartbeat, row.rpc_auth, row.deadline_ns) ==
                (delay.heartbeat, delay.rpc_auth, delay.deadline_ns)
                and row.started_ns <= delay.started_ns <= delay.until_ns <=
                delay.finished_ns <= row.finished_ns]
            require(len(selected) == 1, D.REFUSED_RECEIPT,
                'the original delayed wire is not uniquely captured')
            wire = selected[0]
        # This old authenticated set supplies a route hint ONLY. The later
        # peer source and NEW network response repeat all current validators.
        head = S.CONTROL_HEAD.decode(envelope.open_envelope(earlier.checked.head_env)['body'])
        relays = S.RELAY_SET.decode(envelope.verify('relay-set',
            earlier.checked.blob(head['relay_set_cid']), earlier.checked.control_pubkey).body_bytes)
        routes = [row['peer_id'] for row in relays['entries'] for route in row['public_endpoints']
            if route['service'] == 'bulk' and route['transport'] == 'tcp'
            and multiaddr_hostport(route['multiaddr']) == wire.endpoint]
        require(len(routes) == 1, D.REFUSED_BINDING)
        subjects = [s['participant_id'] for s in self.oracle.run['cpu_execution']['subjects']
            if s['participant_id'] != self.pid]
        require(len(subjects) == 1, D.REFUSED_POLICY)
        directory = self.run_dir.parent
        require(ids.participant_id(read_bytes(directory/'keys/participant.pub', 32)) == self.pid
            and ids.participant_id(read_bytes(directory/'keys/participant-1.pub', 32)) == subjects[0],
            D.REFUSED_AUTH)
        observe = (self.heartbeats.live_refusal if delay is None
            else self.heartbeats.live_submission_refusal)
        peer = dict(journal=directory/'participant-1/dyn/owner-rpc-1.sqlite',
            peer_id=routes[0], observer_id=subjects[0], deadline=end)
        if wire.status != D.REFUSED_DEADLINE:
            # A pre-expiry auth loss can have a genuinely healthy relay.
            # Observe that original refusal, then stop at the wrong cause.
            # No later head can convert it into a numerical timeout.
            observe(wire, **peer)
            raise DynError(D.REFUSED_STATE, 'original heartbeat did not refuse numerical expiry')
        linked = observe(wire, **peer,
            head_after_unix_ms=earlier.original_rank_deadline_unix_ms)
        expired = numerical_expiry(earlier, linked)
        require(type(delay) is ObservedHeartbeatDelay
            and (delay.heartbeat, delay.rpc_auth) == (wire.heartbeat, wire.rpc_auth)
            and delay.original_rank_deadline_unix_ms == expired.original_rank_deadline_unix_ms
            and delay.deadline_ns == wire.deadline_ns
            and earlier.observed_ns <= wire.started_ns <= delay.started_ns <= delay.until_ns
            <= delay.finished_ns <= wire.finished_ns <= delay.deadline_ns, D.REFUSED_RECEIPT)
        require(type(self.watchdog) is N.RankNumericalTimeout
            and self.watchdog.proc is self.proc and self.watchdog.generation == self.generation
            and self.watchdog.progress == earlier.rank_progress[0]
            and self.watchdog.observed_ns >= wire.finished_ns, D.REFUSED_STATE)
        self.verify_reaped(int(N.SupervisorExit.RANK_FAILED))
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        self.expiry = expired
        return expired

    def close(self):
        self.closed = True
        try:
            if self.heartbeats is not None: self.heartbeats.close()
        finally:
            if self.handle is not None: self.handle.close()


def production_dependencies():
    from ops.qual.dyn_fin.cpu import local_clock_status
    deps = N.Dependencies.production()
    deps.read_clock = local_clock_status
    return deps


def join_readers(workers, *, timeout_s):
    """Reap owned readers within ONE local shutdown budget, never per thread.

    A reader may already be inside its original five-second pure native
    query. Teardown must wait for that original bounded operation; this does
    not change its deadline/cancellation or authorize another query/effect.
    """
    end = time.monotonic()+timeout_s
    for worker in workers:
        # observe() records the worker before start(). A failed start owns
        # no thread to join; it must not mask that original failure or keep
        # teardown from joining the other readers that actually started.
        if worker.ident is not None:
            worker.join(timeout=max(0, end-time.monotonic()))
    require(not any(worker.is_alive() for worker in workers), D.REFUSED_STATE,
        'original bounded control reader did not finish')


def run(*, prefix, run_dir, supervisor_args):
    """Original installed supervisor/boot/launch/heartbeat/watchdog/reap path."""
    import mesh
    from mesh.node_supervisor.__main__ import _rejected_argv, parse_args
    from ops.fleet.test_environment import _installed_cpu_package
    prefix, _ = _installed_cpu_package(prefix)
    require(Path(mesh.__file__).resolve() == (prefix/'src/mesh/__init__.py').resolve()
        and cbor._native_container_encode is not None, D.REFUSED_AUTH)
    require(_rejected_argv(supervisor_args) is None, D.REFUSED_AUTH)
    config = parse_args(supervisor_args)
    require(config.cpu is True and config.policy_version == 2 and config.rank_count == 1, D.REFUSED_POLICY)
    fault = RankStopFault(run_dir=run_dir)
    deps = production_dependencies()
    original_open = deps.open_rank_bridge
    stop, errors, workers = threading.Event(), [], []
    def open_bridge(ctx, result):
        bridge = original_open(ctx, result)
        try:
            fault.bind_bridge(bridge)
            fault.bind_heartbeat(result.heartbeat_sink)
        except BaseException:
            bridge.close()
            raise
        return bridge
    def watch():
        try:
            while not stop.is_set():
                try:
                    fault.poll()
                    fault.retain_native(stop)
                    return
                except JournalPending: stop.wait(.01)
        except BaseException as exc: errors.append(exc)
    def observe(proc, rank, generation):
        fault.observe_rank(proc, rank, generation)
        worker = threading.Thread(target=watch, name='m1-stop-rank')
        workers.append(worker)
        worker.start()
    def watchdog(observed):
        try: fault.observe_watchdog(observed)
        except BaseException as exc: errors.append(exc)
    deps.open_rank_bridge, deps.observe_rank = open_bridge, observe
    deps.observe_rank_timeout = watchdog
    try:
        code = N.run_supervisor(config, dependencies=deps)
        stop.set()
        join_readers(workers, timeout_s=fault.oracle.run['limits']['rpc_query_deadline_ms']/1000)
        if errors: raise errors[0]
        fault.verify_reaped(code)
        # Finish passive original in-flight captures before inspecting their
        # error/history result. Teardown cannot grant a new wire attempt.
        if fault.heartbeats is not None: fault.heartbeats.close()
        require(fault.heartbeats is not None and not fault.heartbeats.errors, D.REFUSED_STATE,
            'original heartbeat wire capture was not complete')
        from ops.qual.dyn_fin.causal_relay_health import wait_for_signed_head
        delay = fault.expiry_delay.observed if fault.expiry_delay else None
        require(delay is not None, D.REFUSED_RECEIPT, 'no original delayed wire')
        body, _ = fault.heartbeats._verify_signed(delay.rpc_auth, delay.heartbeat)
        timing = fault.oracle.run['timing']
        # A post-cutoff head might not yet exist when the rank is reaped.
        # No health RPC is opened until its original WAL input exists. Both
        # local readiness and the entire new RPC must finish while the SAME
        # original refused heartbeat still meets its signed freshness limit.
        fresh_until = body['time_unix_ms'] + timing['T_hb_max'] + timing['max_skew']
        end = time.monotonic() + (fresh_until-time.time_ns()/1_000_000)/1000
        wait_for_signed_head(fault.oracle, fault.run_dir.parent/'participant-1/dyn/owner-rpc-1.sqlite',
            after_ms=delay.original_rank_deadline_unix_ms, deadline=end)
        expiry = fault.observe_expiry(deadline=end)
        require(time.time_ns()//1_000_000 <= fresh_until, D.REFUSED_DEADLINE)
        require(fault.watchdog.timeout_ms == 60_000, D.REFUSED_POLICY,
            'stopped trainer requires the signed sixty-second numerical watchdog')
        fault.close()
        from ops.qual.dyn_fin.causal_stopped_wire import retain
        wire_digests = retain(fault.run_dir.parent/'stopped-wire', expiry.earlier, expiry.refusal)
        return dict(component_verified=True, fault_actuated=True, acceptance_pass=False,
            whole_process_control_qualified=False, control='stopped-trainer',
            participant_id=fault.pid, rank_pid=fault.proc.pid, rank_started=list(fault.observed.started),
            generation=fault.generation,
            native_exports=fault.native_exports,
            heartbeat_wire_attempts=len(fault.heartbeats.attempts),
            original_heartbeat_delayed=fault.expiry_delay.observed is not None,
            original_watchdog_observed=True,
            numerical_expiry_observed=True,
            run_object_sha256=ids.sha256(fault.oracle.run_env).hex(),
            watchdog_timeout_ms=fault.watchdog.timeout_ms,
            rank_stopped_ns=fault.observed.observed_ns,
            progress_mark_ns=fault.watchdog.progress_mark_ns, watchdog_ns=fault.watchdog.observed_ns,
            **wire_digests,
            refusal=expiry.refusal.attempt.wire.status.name,
            relay_peer=expiry.refusal.health.peer_id.hex(),
            supervisor_returncode=code, rank_returncode=fault.proc.returncode)
    except Exception as exc:
        # Preserve the exact failed verifier and bounded timing diagnostics.
        # Never serialize request bytes, credentials or frame locals.
        attempts = fault.heartbeats.attempts if fault.heartbeats else ()
        deadline = fault.expiry_delay.reference if fault.expiry_delay else None
        exc.control_diagnostics = dict(stopped=fault.observed is not None,
            watchdog=fault.watchdog is not None, native_exports=fault.native_exports,
            cutoff_ms=deadline.original_rank_deadline_unix_ms if deadline else None,
            delayed=fault.expiry_delay is not None and fault.expiry_delay.observed is not None,
            last_wires=[(wire.status.name if wire.status is not None else wire.outcome_kind,
                wire.started_unix_ms, wire.finished_unix_ms) for wire in attempts[-4:]])
        raise
    finally:
        stop.set()
        try:
            join_readers(workers, timeout_s=fault.oracle.run['limits']['rpc_query_deadline_ms']/1000)
        finally:
            fault.close()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--receipt-stdout', action='store_true')
    parser.add_argument('supervisor_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.receipt_stdout:
        # Keep only a non-inheritable duplicate of the controller's anonymous
        # file. All original supervisor and descendant stdout goes to the log.
        sys.stdout.flush()
        with os.fdopen(os.dup(1), 'w') as receipt:
            os.dup2(2, 1)
            try:
                return _supervise(args, receipt)
            finally:
                sys.stdout.flush()
                os.dup2(receipt.fileno(), 1)
    return _supervise(args, None)


def _supervise(args, receipt):
    tail = args.supervisor_args
    if tail[:1] == ['--']: tail = tail[1:]
    try: result = run(prefix=args.prefix, run_dir=args.run_dir, supervisor_args=tail)
    except Exception as exc:
        reason = str(exc)[:240]
        if receipt is not None:
            print(json.dumps(reason), file=receipt, flush=True)
        print(json.dumps(dict(component_verified=False, acceptance_pass=False,
            whole_process_control_qualified=False, refusal=reason,
            diagnostic=getattr(exc, 'control_diagnostics', {}),
            stack=[(Path(frame.filename).name, frame.name, frame.lineno)
                for frame in traceback.extract_tb(exc.__traceback__)[-8:]])))
        return 3
    report = json.dumps(result, sort_keys=True)
    print(report)
    if receipt is not None:
        print(report, file=receipt, flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
