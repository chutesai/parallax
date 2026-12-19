"""Run the independent live M1 oracle and whole-process controls inside the installed runtime."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import tempfile
import time
import traceback

from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.fleet import test_environment as environment
from ops.qual.dyn_fin.causal_authorization import baseline, verify_stopped_receipt
from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
from ops.qual.dyn_fin.control_tamper import execute as tamper
from ops.qual.dyn_fin.causal_artifacts import copy_public_run, verify_public_transcript, verify_requested_recipe
from ops.qual.dyn_fin.causal_completion import write as write_completion
from ops.qual.dyn_fin.causal_session import CausalSession
from ops.qual.dyn_fin.cpu import QUALIFICATION_HIDDEN, SESSION_BUDGET_S, qualification_policy, verify_drain_receipt
from ops.qual.dyn_fin.m1 import OwnedProcesses


@contextmanager
def termination_scope():
    """Unwind the ORIGINAL session owner on a parent cancellation."""
    def terminate(signum, frame):raise KeyboardInterrupt('causal controller terminated')
    previous = signal.signal(signal.SIGTERM, terminate)
    try:yield
    finally:signal.signal(signal.SIGTERM, previous)


def watch(session, *, directory, out):
    """Observe before donor exit; generic teardown never proves departure."""
    with CausalSession.from_production(session, directory=directory) as observer:
        handles = session['handles']
        live = [(f'{role}[{i}]', p) for role in ('voters', 'relays', 'participants')
            for i, p in enumerate(handles.get(role, ())) if p is not observer.exits.proc]
        require(all(type(p) is subprocess.Popen for _, p in live), D.REFUSED_AUTH)
        budget = ReadBudget(observer.collector.deadline)
        with budget.locked(session['processes'].tracker._lock):
            require(all(session['processes'].tracker._procs.get(p.pid) is p for _, p in live), D.REFUSED_AUTH)

        receiver_exits = [directory / volume / 'supervisor_exit.json'
            for proc, volume in zip(handles['participants'], ('participant', 'participant-1'))
            if proc is not observer.exits.proc]

        def check_live():
            for role, proc in live:
                code = proc.poll()
                if code is not None:
                    raise DynError(D.REFUSED_STATE,
                        f'original {role} pid={proc.pid} returncode={code} exited before causal completion')

            # The supervisor publishes its terminal decision before Python
            # exits. poll() alone can still report a live PID in that window.
            for path in receiver_exits:
                require(not os.path.lexists(path), D.REFUSED_STATE,
                    'baseline receiver recorded an exit before causal completion')

        while True:
            check_live()
            _, completed = observer.poll()
            if completed is not None:
                # The final native denial can perform network I/O. The
                # original processes and budget must survive that observation.
                check_live()
                budget.check()
                # The donor has already exited naturally and the final probe
                # has completed. Ask only the original surviving supervisor to
                # shut down while its relays, voters and rank are still running.
                receiver, = (p for p in handles['participants'] if p is not observer.exits.proc)
                receiver.terminate()
                require(receiver.wait(timeout=max(0, budget.deadline - time.monotonic())) == 0, D.REFUSED_STATE,
                    'baseline receiver failed during orderly shutdown')
                return completed, observer.collector.oracle
            time.sleep(.01)


def stopped_evidence(code, output, run_sha, donor):
    """The observed exit of the exact installed fault owner is mandatory.

    Only that process owns the kernel stop, original watchdog and live wire
    observations. Its fixed entry returns zero after verifying all three.
    """
    require(0 < len(output) <= 16 << 10 and output.strip(), D.REFUSED_STATE,
        'installed stopped trainer did not return its bounded receipt')
    row = json.loads(output)
    if code == 3 and type(row) is str and 0 < len(row) <= 240 and row.isprintable():
        raise DynError(D.REFUSED_STATE, 'installed stopped trainer refused: '+row)
    require(code == 0, D.REFUSED_STATE, 'installed stopped trainer did not complete its control')
    verify_stopped_receipt(row)
    require(row['run_object_sha256'] == run_sha and row['participant_id'] == donor,
        D.REFUSED_BINDING, 'stopped trainer report differs from the signed control run')
    return row


def reaped_fleet(session, *, baseline_directory=None):
    """Read each original child status after the production owner has finished teardown."""
    table = session['processes']
    require(type(table) is environment.ProcessTable, D.REFUSED_AUTH, 'original process table required')
    expected = {}
    for group, roles in (('voters', ('etcd',) * 3), ('relays', ('relay-0', 'relay-1', 'relay-2')),
            ('participants', ('participant-0', 'participant-1'))):
        children = session['handles'][group]
        require(len(children) == len(roles), D.REFUSED_RECEIPT, 'incomplete fleet process group')
        for child, role in zip(children, roles, strict=True):
            require(type(child) is subprocess.Popen and child.pid not in expected, D.REFUSED_AUTH,
                'each fleet role requires a distinct original process')
            expected[child.pid] = (child, role)
    rows = []
    for record in table.records:
        registered = expected.pop(record['pid'], None)
        require(registered is not None and registered[0] is record['proc'] and registered[1] == record['role'],
            D.REFUSED_AUTH,
            'fleet process differs from the original registered role')
        child, role = registered
        code = child.poll()
        require(type(code) is int, D.REFUSED_STATE, 'fleet process is still running after teardown')
        rows.append(dict(pid=child.pid, role=role, state='reaped', returncode=code))
    require(not expected, D.REFUSED_RECEIPT, 'missing registered fleet process')
    # Direct children may all exit before their detached descendants. Only
    # the original owner can finish the ancestry scan and release its handles.
    tracker = table.tracker
    require(table.cleanup_complete and type(tracker) is OwnedProcesses and tracker._stop.is_set()
        and tracker._watcher is None and not tracker._procs and not tracker._identities
        and not tracker._descendant_roots, D.REFUSED_STATE, 'original descendant teardown is incomplete')
    if baseline_directory is not None:
        volumes = {'participant-0': 'participant', 'participant-1': 'participant-1'}
        for row in rows:
            if row['role'] in volumes:
                require(row['returncode'] == 0, D.REFUSED_STATE,
                    f"baseline {row['role']} exited {row['returncode']}")
                volume = baseline_directory/volumes[row['role']]
                decision = json.loads(read_bytes(volume/'supervisor_exit.json', 4096))
                require(type(decision) is dict and type(decision.get('code')) is int
                    and decision['code'] == 0 and decision.get('exit_class') == 'shutdown'
                    and decision.get('status_name') == 'OK', D.REFUSED_STATE,
                    f"baseline {row['role']} supervisor recorded an unclean exit")
                boot = volume/'dyn/cpu-causal'
                row['join_request_sha256'] = ids.sha256(read_bytes(boot/'join-request.cbor', 64 << 10)).hex()
    return rows


def stopped_session(*, root, prefix, out, package, options):
    with tempfile.TemporaryFile(dir=out.parent) as receipt, environment.production_session(
            out=out, stopped_trainer_control_root=root, stopped_receipt_stdout=receipt, **options) as session:
        oracle = external_oracle(out/'run')
        require(oracle.run['execution_profile'] == 'cpu' and oracle.run['timing']['T_rank'] == 60_000
            and [p['digest'] for p in oracle.run['packages']] == [bytes.fromhex(package)],
            D.REFUSED_BINDING)
        owner = session['handles']['participants'][0]
        record, = (r for r in session['processes'].records if r['role'] == 'participant-0')
        require(type(owner) is subprocess.Popen and record['proc'] is owner, D.REFUSED_AUTH)
        code = owner.wait(timeout=max(0, session['deadline']-time.monotonic()))
        receipt.seek(0)
        report = stopped_evidence(code, receipt.read((16 << 10)+1),
            ids.sha256(oracle.run_env).hex(), oracle.run['cpu_ownership']['initial_holder'])
        # The fault owner observed this birth token at SIGSTOP. Join it to
        # the controller's independent ancestry samples before teardown
        # releases the registry, even if the kernel has since reused the PID.
        tracker = session['processes'].tracker
        started, pid = report.get('rank_started'), report.get('rank_pid')
        require(type(pid) is int and pid > 1 and isinstance(started, list) and 1 <= len(started) <= 2
            and all(type(part) is int and part >= 0 for part in started),
            D.REFUSED_RECEIPT, 'invalid stopped rank identity')
        with ReadBudget(session['deadline']).locked(tracker._snapshot_lock):
            require(tracker._probe_error is None and not tracker._stop.is_set()
                and owner in tracker._descendant_roots.get((pid, tuple(started)), ()),
                D.REFUSED_AUTH, 'stopped rank identity was not observed under the original fault owner')
    from ops.qual.dyn_fin.causal_stopped_wire import verify
    verify(out/'stopped-wire', report, oracle)
    return dict(report, package_sha256=package, processes=reaped_fleet(session))


def baseline_session(*, root, prefix, out, package, options):
    directory = out/'session'
    refusal = None
    with environment.production_session(out=directory, **options) as session:
        require(tuple(len(session['handles'][k]) for k in ('voters', 'relays', 'participants'))
            == (3, 3, 2), D.REFUSED_STATE)
        argv = session['manifest']['commands']['participant']['argv']
        bootstrap = argv[argv.index('--bootstrap')+1]
        try:
            completion, oracle = watch(session, directory=directory, out=out)
        except Exception as exc:
            refusal = exc

    if refusal is None:
        try:
            processes = reaped_fleet(session, baseline_directory=directory)
            authority = baseline(completion, package)
            transcript = write_completion(out, completion)
            run_hash = copy_public_run(directory/'run', out/'artifacts', oracle)
            require(run_hash == ids.sha256(completion.denied.probe.checked.run_env).hex(), D.WRONG_RUN)
            transcript['root_pubkey_sha256'] = ids.sha256(oracle.anchors.root_pubkey).hex()
        except Exception as exc:
            refusal = exc

    # Only a completed teardown reaches the separate victim. An incomplete
    # observation still has its original sealed run and installed package.
    run_dir = directory/'run' if refusal is not None else out/'artifacts'
    try:
        victim = tamper(root, out/'tamper', run_dir=run_dir, bootstrap=bootstrap,
            installed_prefix=prefix)
        require(victim['installed_package_sha256'] == package, D.REFUSED_DIGEST)
    except Exception as exc:
        if refusal is None:
            raise
        print(json.dumps(dict(control='tamper', refusal=str(exc)[:240], acceptance_pass=False)), flush=True)
        raise refusal from exc
    if refusal is not None:
        print(json.dumps(victim, sort_keys=True), flush=True)
        raise refusal
    return authority, transcript, processes, victim


def run(*, root, prefix, out, stopped_only=False, steps=3):
    """An exception in any verifier or teardown prevents a success receipt."""
    import mesh
    prefix, package = environment._installed_cpu_package(prefix)
    require(Path(mesh.__file__).resolve() == (prefix/'src/mesh/__init__.py').resolve()
        and cbor._native_container_encode is not None, D.REFUSED_AUTH,
        'controller must execute the verified installed runtime')
    root, out = Path(root).absolute(), Path(out).absolute()
    require(out.is_dir() and not any(p.is_symlink() for p in (out, *out.parents))
        and not (out/'controller-result.json').exists(), D.REFUSED_AUTH)
    require(type(steps) is int and steps in (3, 4), D.REFUSED_POLICY)
    options = dict(sealed_topology=root/'ops/qual/dyn_fin/topologies/local-cpu.json',
        deadline_s=SESSION_BUDGET_S, process_limit=16, installed_package=prefix,
        diagnostic_trace=os.environ.get('MESH_DYN_TRACE') == '1', measured_session_join=True,
        **qualification_policy(steps=steps))
    # Seal the baseline only after the independent 60s fault lifecycle.
    # Its public credentials are checked at receipt time by the caller.
    stopped = stopped_session(root=root, prefix=prefix, out=out/'stopped-session',
        package=package['sha256'], options=options)
    stopped_dir = out/'stopped-session/run'
    verify_requested_recipe(stopped_dir, external_oracle(stopped_dir), steps, hidden=QUALIFICATION_HIDDEN)
    if stopped_only:
        return stopped
    authority, transcript, processes, victim = baseline_session(root=root, prefix=prefix, out=out,
        package=package['sha256'], options=options)
    require(stopped['run_object_sha256'] != authority['run_object_sha256'], D.WRONG_RUN)
    transcript.update(baseline=authority, processes_started=processes, controls={'tamper': victim, 'stopped-trainer': stopped,
        'drain-authorization': authority['drain_authorization']},
        acceptance_pass=True, whole_process_controls_qualified=True)
    verify_drain_receipt(transcript)
    verify_public_transcript(out, transcript, requested_steps=steps, requested_hidden=QUALIFICATION_HIDDEN)
    raw = (json.dumps(transcript, sort_keys=True)+'\n').encode()
    with (out/'controller-result.json').open('xb') as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for name in ('root', 'prefix', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(3, 4), default=3)
    parser.add_argument('--stopped-trainer-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        with termination_scope():
            receipt = run(root=args.root, prefix=args.prefix, out=args.out, stopped_only=args.stopped_trainer_only, steps=args.steps)
    except Exception as exc:
        refusal = str(exc)
        if isinstance(exc, sqlite3.Error) and getattr(exc, 'sqlite_errorname', None):
            refusal = f'{exc.sqlite_errorname}: {refusal}'
        print(json.dumps(dict(component_verified=False, acceptance_pass=False,
            whole_process_controls_qualified=False, refusal=refusal[:240],
            origin=[f'{Path(frame.filename).name}:{frame.lineno}:{frame.name}'
                for frame in traceback.extract_tb(exc.__traceback__)[-8:]])))
        return 3
    print(json.dumps(receipt) if args.stopped_trainer_only else receipt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
