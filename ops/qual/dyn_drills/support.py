"""Campaign ownership, process provenance and exact identity cleanup."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shutil
import shlex
import stat
import subprocess
import sys
import threading
import time
import uuid

from mesh.atomic_fs import rename_exclusive

REPO = Path(__file__).resolve().parents[3]
LOCK_ROOT = Path(os.environ.get('MESH_DYN_LOCK_ROOT', '/opt/parallax/mesh/_logs'))
if not LOCK_ROOT.is_absolute():
    raise ValueError('MESH_DYN_LOCK_ROOT must be an absolute shared directory')
HEAVY = LOCK_ROOT / 'HEAVY.lock'
PYTHON = Path('/opt/parallax/mesh/.venv/bin/python')


def require_campaign_owner(*, directory=HEAVY):
    """Validate inherited ownership; never take a second lock in a child."""
    owner = os.environ.get('M_DYN_LOCK_OWNER')
    if not owner or not (directory / 'owner').is_file() or (directory / 'owner').read_text().strip() != owner:
        raise RuntimeError('gate-owned HEAVY scope required')
    return owner


def campaign_deadline(timeout_s, *, owner=None):
    """Cap a local monotonic budget by the inherited owner's absolute end."""
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('invalid campaign deadline')
    owner = require_campaign_owner() if owner is None else owner
    fields = dict(item.split('=', 1) for item in owner.split() if '=' in item)
    remaining = (int(fields.get('end_unix_ns', '0')) - time.time_ns()) / 1e9
    if remaining <= 0:
        raise TimeoutError('inherited campaign deadline expired or absent')
    return time.monotonic() + min(timeout_s, remaining)


def gate_job_catalog(*, root=REPO, scratch=None):
    """One exact-argv catalog. Null signed input hashes block acceptance."""
    import ast
    import hashlib
    from ops.qual.dyn_drills.fin_stage1 import CASES, COMMON
    root = Path(root)
    scratch = Path(scratch or root / '.artifacts/fin/gate')
    paths = ('ops/qual/dyn_fin/m1.py', 'ops/fleet/test_environment.py',
        'ops/qual/dyn_drills/fin_stage1.py', 'ops/qual/dyn_drills/support.py',
        'ops/qual/dyn_drills/run.py', 'ops/qual/dyn_sim/fin_payload.py',
        'tests/qual/dyn_fin/no_r5/run.py', 'docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md')
    source = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root, text=True, timeout=10).strip()
    head, git_tree = git('rev-parse', 'HEAD'), git('rev-parse', 'HEAD^{tree}')
    dirty = bool(git('status', '--porcelain=v1', '--untracked-files=all'))
    jobs = []
    def add(name, args, *, selector=None, timeout=900, host='CPU', locks='gate', evidence=()):
        jobs.append(dict(id=name, argv=[str(PYTHON), *args], selector=selector,
            timeout_s=timeout, host_class=host, lock_owner=locks,
            locks=['GATE', 'HEAVY'], worktree=str(root.resolve()),
            input_hashes=dict(git_head=head, git_tree=git_tree, git_dirty=dirty, source=source, package=None, run_object=None,
                              trusted_root=None, measured_budget=None),
            mandatory_evidence=['exact HEAD/tree and clean status', 'actual exit/counts/duration',
                'signed package/run/root bindings', 'no skipped/xfail/unexecuted acceptance',
                'owned process cleanup', *evidence],
            scheduled=False, actual_result=None, acceptance_pass=False))
    def test(name, selector, **kw):
        add(name, ['-m', 'pytest', '-q', '-n', '0', '-o', 'addopts=', '-m', 'heavy',
            '-p', 'no:cacheprovider', '--basetemp', str(scratch/name/'pytest'),
            '--junitxml', str(scratch/name/'result.xml'), selector], selector=selector, **kw)
    for name in ('test_m1_e2e_full_production_cpu_loop',
                 'test_m1_e2e_second_participant_installs_committed_head',
                 'test_m1_e2e_operator_drain_exact_handoff_leave'):
        test('m1-' + name, 'tests/qual/dyn_fin/m1/test_e2e_cases.py::' + name,
             evidence=['signed causal byte exports and accepted cut inclusion'])
    for name in ('test_production_graph_context_grant_unavailable_opening_blocked_and_failover',
                 'test_c06_complete_production_dependencies_and_actual_grant',
                 'test_production_startup_failure_exits_without_authorities'):
        test('svc09-' + name, 'tests/dyn/fin_services/test_production.py::' + name)
    test('stage1-common', COMMON)
    for case in CASES:
        test('stage1-' + case.case_id, case.selector, timeout=case.timeout_s,
            host=('hardware' if case.scope == 'hardware' else
                  'Linux' if case.scope in ('linux', 'cpu+isolated-filesystem') else 'CPU'),
            evidence=['gate-proven M1 on same head', 'actual fault delivery and signed before/after cuts'])
    tree = ast.parse((root/'tests/qual/dyn_fin/no_r5/run.py').read_text())
    features = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'FEATURES' for t in n.targets))
    for feature in features:
        test('no-r5-' + feature,
            'tests/qual/dyn_fin/no_r5/test_production.py::test_no_r5_feature[' + feature + ']',
            evidence=['actual production outputs with R5/config/token/onboarding absent'])
    test('120s-canary', 'tests/dyn/fin_rollout/test_gate_deadline.py::test_real_120_second_canary_deadline',
         timeout=300, evidence=['original monotonic 120s deadline and real upgrade outcomes'])
    add('m1-cli', ['-m', 'ops.qual.dyn_fin.m1', '--cpu', '--steps', '4', '--participants', '2',
        '--relay-count', '3', '--out', str(scratch/'m1-cli')])
    add('testenv-local-seal', ['-m', 'ops.fleet.test_environment', '--local', '--cpu',
        '--out', str(scratch/'testenv-local-seal')])
    for mode in ('--plan-only', '--execute'):
        name = 'stage1-' + mode[2:]
        add(name, ['-m', 'ops.qual.dyn_drills.fin_stage1', '--at', 'all', mode,
            '--out', str(scratch/name)])
        if mode == '--plan-only':
            jobs[-1]['evidence_class'] = 'readiness-only'
    add('no-r5-preflight', ['-m', 'tests.qual.dyn_fin.no_r5.run', '--preflight',
        '--out', str(scratch/'no-r5-preflight')])
    jobs[-1]['evidence_class'] = 'readiness-only'
    add('AT35', ['-m', 'ops.qual.dyn_sim.fin_payload', '--nodes', '4', '--streaming',
        '--shape', 'fine3_f7168_k10', '--out', str(scratch/'AT35')], timeout=10800,
        evidence=['signed measured R-BUDGET', 'four-node upload/receipt/fetch/EF bytes', 'native packed words'])
    add('full-churn', ['-m', 'ops.qual.dyn_drills.run', '--at', 'AT-18', '--full-churn',
        '--duration', '7200', '--out', str(scratch/'full-churn')], timeout=10800,
        locks='ops.qual.dyn_drills.support.campaign_scope (inherits gate HEAVY)',
        evidence=['7200s real churn', '99.5% overall AND each window'])
    add('T06', ['-m', 'ops.qual.dyn_netqual.run', '--all', '--topology',
        str(root/'ops/qual/dyn_netqual/topologies/t06-isolated.json'),
        '--host-seal', str(scratch/'inputs/host.json'), '--artifact-seal', str(scratch/'inputs/artifacts.json'),
        '--evidence', str(scratch/'T06-evidence'), '--out', str(scratch/'T06')], host='Linux',
        evidence=['Linux 6.x/8 vCPU/32 GiB/40 GiB free/iproute2/nftables',
                  'isolated user+network namespaces/delegated CAP_NET_ADMIN', 'real shared SNAT/Q copy'])
    # Source readiness is catalogued separately from acceptance; marker is fixed.
    for i, selectors in enumerate((['tests/dyn/fin_runnerend'],
        ['tests/qual/dyn_fin/m1', 'tests/qual/dyn_fin/stage1', 'tests/qual/dyn_fin/payload'],
        ['tests/dyn/fin_testenv', 'tests/qual/dyn_netqual', 'tests/qual/dyn_fin/no_r5'])):
        add('scoped-' + str(i), ['-m', 'pytest', '-q', '-n', '0', '-o', 'addopts=',
            '-m', 'not heavy', '-p', 'no:cacheprovider', '--basetemp', str(scratch/f'scoped-{i}/pytest'), *selectors])
        jobs[-1].update(evidence_class='source-readiness', locks=[], lock_owner=None)
    return dict(schema='fin-runnerend-gate-jobs-v1', owner='gate', jobs=jobs,
        scheduled=False, acceptance_pass=False, cleanup='delete each basetemp and gate scratch after EVERY invocation',
        input_rule='Gate must fill and verify all null signed hashes; collection/readiness/refusal never closes acceptance')


@contextmanager
def campaign_scope(label, *, hold_s, directory=HEAVY):
    if os.environ.get('M_DYN_LOCK_OWNER'):
        owner = require_campaign_owner(directory=directory)
        # The parent keeps both locks and the execution deadline. A nested
        # worker cannot extend the announced absolute end of the outer scope.
        fields = dict(item.split('=', 1) for item in owner.split() if '=' in item)
        end = int(fields.get('end_unix_ns', '0'))
        if end <= time.time_ns():
            raise TimeoutError('inherited campaign deadline expired or absent')
        receipt = dict(owner=owner, inherited=True, released=False,
                       planned_end_unix_ns=end, hold_limit_s=hold_s)
        try:
            yield receipt
        finally:
            if require_campaign_owner(directory=directory) != owner:
                raise RuntimeError('HEAVY ownership changed during inherited scope')
            receipt['scope_exited_unix_ns'] = time.time_ns()
    else:
        with campaign_lock(label, directory=directory, hold_s=hold_s) as receipt:
            yield receipt


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.new')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    temp.replace(path)


def _archive_expired_campaign(directory):
    """Preserve a bounded, expired owner's record only after the kernel reports ESRCH."""
    import fcntl

    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # Two waiters can both observe ESRCH. Serialize the identity check
            # and rename on the original inode, including across replacement.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner_fd = os.open('owner', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            try:
                if not stat.S_ISREG(os.fstat(owner_fd).st_mode):
                    return False
                record = os.read(owner_fd, 4097)
            finally:
                os.close(owner_fd)
            match = re.fullmatch(rb'M [^\r\n]+ pid=([1-9][0-9]{0,9}) nonce=([0-9a-f]{32}) '
                rb'end_unix_ns=([1-9][0-9]{0,19}) hold_limit_s=([.0-9eE+\-]{1,32})\n', record)
            if not match or not 0 < float(match[4]) <= 10800 or time.time_ns() < int(match[3]):
                return False
            try:
                os.kill(int(match[1]), 0)
            except ProcessLookupError:
                pass
            else:
                return False
            if not os.path.samestat(os.fstat(fd), directory.lstat()):
                return False
            archive = directory.with_name(directory.name + '.stale-' + match[2].decode('ascii'))
            if os.path.lexists(archive):
                return False
            directory.rename(archive)
            return True
        finally:
            os.close(fd)
    except (OSError, OverflowError, ValueError):
        # A foreign lock, concurrent release, unsupported probe or ambiguous
        # process identity leaves acquisition on its ordinary bounded wait.
        return False


@contextmanager
def campaign_lock(label, *, directory=HEAVY, wait_s=5400, load=None, hold_s=None):
    if hold_s is not None and (hold_s <= 0 or hold_s > 10800):
        raise ValueError('HEAVY hold must be positive and at most 3 hours')
    load = load or (lambda: os.getloadavg()[0])
    nonce = uuid.uuid4().hex
    private = directory.with_name(f'.{directory.name}.{nonce}')
    identity = f'M {label} pid={os.getpid()} nonce={nonce}'
    start = time.monotonic()
    while True:
        observed_load = load()
        if observed_load < 12:
            private.mkdir()
            try:
                acquired = time.time_ns()
                end = acquired+int(hold_s*1e9) if hold_s is not None else None
                owner = identity if end is None else f'{identity} end_unix_ns={end} hold_limit_s={hold_s}'
                (private/'owner').write_text(owner+'\n')
                try:
                    rename_exclusive(private, directory)
                    break
                except FileExistsError:
                    if _archive_expired_campaign(directory):
                        continue
            finally:
                if private.exists():
                    (private/'owner').unlink(missing_ok=True)
                    private.rmdir()
        if time.monotonic()-start >= wait_s:
            raise TimeoutError('lock wait exhausted')
        # A minute per campaign rule; the CLI prints its waiting state first.
        time.sleep(min(60, max(0, wait_s-(time.monotonic()-start))))
    receipt = dict(owner=owner, acquired_unix_ns=acquired, planned_end_unix_ns=end, hold_limit_s=hold_s,
        load_average_1m=observed_load, wait_s=time.monotonic()-start, released=False)
    try:
        yield receipt
    finally:
        # Never remove another runner's directory, even after manual interference.
        original_failure = sys.exc_info()[0] is not None
        try:
            current_owner = (directory/'owner').read_text().strip()
        except FileNotFoundError:
            current_owner = None
        if current_owner != owner:
            receipt['release_error'] = 'HEAVY ownership changed; foreign lock preserved'
        elif set(directory.iterdir()) != {directory/'owner'}:
            receipt['release_error'] = 'HEAVY directory contains unexpected entries; lock preserved'
        if 'release_error' in receipt:
            if not original_failure:
                raise RuntimeError(receipt['release_error'])
        else:
            # A process exit during deletion can leave private debris. The
            # shared name always denotes a directory with its owner intact.
            rename_exclusive(directory, private)
            (private/'owner').unlink()
            private.rmdir()
            receipt.update(released=True, released_unix_ns=time.time_ns())


@contextmanager
def inherited_campaign_scope(label, evidence, *, runtime_s, cleanup=None, directory=HEAVY):
    """Adapt a package recipe's receipt to the already-held M campaign lock.

    This scope does not release HEAVY. The M worker watchdog bounds its entire
    lifetime, including the recipe's fixture setup and teardown.
    """
    owner = os.environ['M_DYN_LOCK_OWNER']
    if (directory/'owner').read_text().strip() != owner:
        raise RuntimeError('inherited HEAVY ownership mismatch')
    receipt = dict(owner=owner, inherited=True, label=label,
        acquired_unix_ns=time.time_ns(), scope_exited=False,
        requested_recipe_watchdog_s=runtime_s, watchdog='M parent worker deadline')
    write_json(evidence, receipt)
    try:
        yield receipt
    finally:
        try:
            if cleanup:
                cleanup()
        finally:
            if (directory/'owner').read_text().strip() != owner:
                raise RuntimeError('inherited HEAVY ownership changed')
            receipt.update(scope_exited=True, scope_exited_unix_ns=time.time_ns())
            write_json(evidence, receipt)


def process_table():
    # Absolute executable + close_fds=False uses posix_spawn on the shared Mac.
    # Avoid forking a process with active gRPC threads (R0 r27).
    output = subprocess.run([shutil.which('ps') or '/bin/ps', '-axo',
        'pid=,ppid=,lstart=,command='], capture_output=True, text=True,
        timeout=5, check=True, close_fds=False).stdout
    rows = {}
    for line in output.splitlines():
        fields = line.strip().split(None, 7)
        if len(fields) == 8:
            pid, ppid = map(int, fields[:2])
            try:
                argv = shlex.split(fields[7])
            except ValueError:
                argv = [fields[7]]  # ps does not preserve shell quoting.
            rows[pid] = dict(pid=pid, ppid=ppid, identity=' '.join(fields[2:7]),
                             command=fields[7], argv=argv,
                             argv_origin='ps command; exact direct argv is in events.jsonl')
    return rows


class ProcessTree:
    """Remember descendants while alive, including children that later reparent.

    Only PID+start-identity pairs observed below our worker may be signalled.
    The pytest plugin adds exact argv for short-lived direct Popen children.
    """
    def __init__(self, root):
        self.worker = root if isinstance(root, subprocess.Popen) else None
        self.root = root.pid if self.worker is not None else root
        self.handles = {}
        self.rows = {}
        self._root_handle = None
        self._root_sampled = False
        self._sample_lock = threading.Lock()
        self.errors = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        with self._sample_lock:
            return self._sample()

    def _sample(self):
        from ops.qual.dyn_fin.m1 import _ProcessHandle, _observe_direct_child
        table = process_table()
        if not self._root_sampled:
            if self.worker is not None:
                self._root_sampled, self._root_handle = _observe_direct_child(self.worker)
            else:
                try:
                    self._root_handle = _ProcessHandle(self.root)
                except ProcessLookupError:
                    pass
                self._root_sampled = True
            if self._root_handle is not None:
                self.handles[self.root, self._root_handle.started] = self._root_handle

        by_parent = {}
        for pid, row in table.items():
            by_parent.setdefault(row['ppid'], []).append(pid)
        # ps supplies candidate edges and diagnostic argv. Only a live
        # kernel handle can establish ancestry, including after reparenting.
        observed = set()
        now = time.monotonic()
        def remember(child):
            key = child.pid, child.started
            observed.add(key)
            retained = self.handles.setdefault(key, child)
            if retained is not child:
                child.close()
            return retained

        for key, parent in tuple(self.handles.items()):
            if key in observed or not parent.is_running():
                continue
            observed.add(key)
            parent.observe_children(remember, children_of=lambda pid: by_parent.get(pid, ()))
        for key in observed:
            pid, started = key
            if pid in table:
                row = self.rows.setdefault(key, dict(table[pid], first_seen=now, native_start_token=started))
                row['last_seen'] = now
        return table

    def _run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as exc:
                self.errors.append(str(exc))
            self.stop.wait(.25)

    def start(self):
        self.sample()
        self.thread.start()
        return self

    def _bind_worker(self, worker):
        from ops.qual.dyn_fin.m1 import CleanupIncomplete, _process_identity

        if (not isinstance(worker, subprocess.Popen) or worker.pid != self.root
                or (self.worker is not None and self.worker is not worker)):
            raise CleanupIncomplete('teardown requires the original direct worker')
        if self.worker is not None:
            return

        # PID-only callers must tie the Popen to the independently observed
        # birth before using it for signals. A completed wait alone cannot.
        root = self._root_handle
        worker.poll()
        if not worker._waitpid_lock.acquire(blocking=False):
            raise CleanupIncomplete('cannot bind worker during a concurrent wait')
        try:
            if worker.returncode is None:
                parent, _, birth, _ = _process_identity(worker.pid)
                if root is None or parent != os.getpid() or birth != root.started:
                    raise CleanupIncomplete('worker differs from the observed root birth')
                root.child = worker
            elif root is not None and root.is_running():
                raise CleanupIncomplete('reaped worker differs from the live observed root')
            self.worker = worker
        finally:
            worker._waitpid_lock.release()

    def finish(self, worker):
        from ops.qual.dyn_fin.m1 import OwnedProcesses
        with self._sample_lock:
            self._bind_worker(worker)
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(6)
        try:
            self.sample()
        except Exception as exc:
            self.errors.append(str(exc))
        leaked = set()
        registry = OwnedProcesses()
        registry._procs[self.root] = worker
        if self._root_handle is None:
            # The first process-table read may have failed before sampling
            # the worker. Retry its birth from the original Popen at cleanup.
            registry._pending_roots.add(worker)
        for key, handle in self.handles.items():
            registry._identities[key] = handle
            if handle is not self._root_handle:
                registry._descendant_roots[key] = {worker}
                try:
                    if handle.is_running():
                        leaked.add(handle.pid)
                except ProcessLookupError:
                    pass
                except Exception as exc:
                    self.errors.append(str(exc))
        try:
            registry.cleanup(grace_s=3)
        except Exception as exc:
            self.errors.append(str(exc))
            # Cleanup can itself discover a later descendant. Keep its
            # kernel handle for this report and any subsequent teardown.
            self.handles.update(registry._identities)
        remaining = []
        for (pid, _), handle in self.handles.items():
            try:
                if handle.is_running() and handle.status() != 'Z':
                    remaining.append(pid)
            except ProcessLookupError:
                pass
            except Exception as exc:
                self.errors.append(str(exc))
                remaining.append(pid)
            finally:
                if pid not in remaining:
                    handle.close()
        if worker.returncode is None and self.root not in remaining:
            remaining.append(self.root)
        return dict(ok=not remaining and not self.errors and not leaked,
                    complete=not remaining and not self.errors,
                    leaked_pids=sorted(leaked), remaining_pids=remaining,
                    inspection_errors=self.errors, processes=list(self.rows.values()))
