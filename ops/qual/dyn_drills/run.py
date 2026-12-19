"""Run one or more real-package ATs; exit 0 PASS, 1 FAIL, 2 incomplete.

    python -m ops.qual.dyn_drills.run --at AT-23 --out .artifacts/m_r5/AT-23

Every acceptance plan is conservative heavy (>60s is possible). The CLI is
explicit opt-in; ordinary pytest collects only the small runner regressions.
"""
from dataclasses import asdict
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from .model import ATS, COMMON, load_drill, verdict
from .support import REPO, PYTHON, ProcessTree, campaign_scope, campaign_deadline, write_json


def prepare_output(path, repo=REPO):
    path, repo = Path(path).resolve(), Path(repo).resolve()
    try:
        relative = path.relative_to(repo)
    except ValueError:
        relative = None
    if relative is not None:
        protected = (repo/'tests/qual/dyn_drills/evidence', repo/'tests/dyn/m/evidence')
        if any(path.is_relative_to(p) for p in protected) and os.environ.get('MESH_DYN_WRITE_EVIDENCE') != '1':
            raise ValueError('versioned evidence directory requires opt-in MESH_DYN_WRITE_EVIDENCE=1')
        tracked = subprocess.run(['git', '-C', str(repo), 'ls-files', '--', str(relative)],
            capture_output=True, text=True, check=True).stdout
        if tracked and os.environ.get('MESH_DYN_WRITE_EVIDENCE') != '1':
            raise ValueError('tracked output requires opt-in MESH_DYN_WRITE_EVIDENCE=1')
    # [DECISION] Evidence is immutable per invocation, even with write opt-in.
    # A fresh directory prevents a stale PASS being mistaken for this run.
    if path.exists():
        raise ValueError(f'output exists; choose a fresh directory: {path}')
    path.mkdir(parents=True)
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(drill):
    def git(*args):
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True,
            text=True, check=True).stdout.strip()
    roots = ['mesh/control', 'mesh/identity', 'mesh/discovery', 'mesh/data',
        'mesh/participant', 'mesh/node_supervisor', 'mesh/runtime',
        'tests/dyn', 'pxp2p/src', 'pxp2p/Cargo.toml', 'pxp2p/Cargo.lock',
        'scripts/experiment_local_parallax_c_sweep.py', 'docs/ops/dynamic_fleet/CONTRACTS.md']
    paths = set(git('ls-files', '--', *roots).splitlines())
    paths.update(str(p.relative_to(REPO)) for base in ('ops/qual/dyn_drills', 'tests/qual/dyn_drills')
                 for p in (REPO/base).glob('*.py'))
    sources = {path: sha256(REPO/path) for path in sorted(paths) if (REPO/path).is_file()}
    binaries = {}
    etcd = os.environ.get('DYN_ETCD_BIN')
    for path in [etcd, REPO/'pxp2p/target/debug/pxp2p',
                 *(REPO/'pxp2p/target/debug/deps').glob('r0_discovery_responder-*')]:
        if path and Path(path).is_file():
            if str(path).endswith(('.d', '.o')):
                continue
            binaries[str(path)] = sha256(path)
    return dict(head=git('rev-parse', 'HEAD'), status=git('status', '--short'),
        python=sys.version, executable=sys.executable, platform=platform.platform(),
        source_sha256=sources, binary_sha256=binaries,
        binary_source_binding={path: 'prebuilt, source-binding unverified' for path in binaries},
        plan=asdict(drill), invocation=sys.argv,
        dependency_versions={name: importlib.metadata.version(name)
            for name in ('torch', 'grpcio', 'pytest', 'PyNaCl', 'numpy', 'protobuf')},
        environment={k: os.environ.get(k) for k in ('DYN_ETCD_BIN', 'MESH_DYN_WRITE_EVIDENCE', 'UV_NO_CACHE')})


def run_drill(drill, out, *, duration=600, bandwidth_target=100, full_churn=False):
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(bandwidth_target) or bandwidth_target <= 0:
        raise ValueError('duration and bandwidth target must be finite and positive')
    if full_churn:
        if drill.at != 'AT-18' or duration != 7200:
            raise ValueError('full churn requires AT-18 and exactly 7200 seconds')
        if not any('tests/qual/dyn_fin/stage1/test_production.py' in node for node in drill.nodes):
            from .at18 import FULL_DRILL
            drill = FULL_DRILL
    if drill.at == 'AT-18' and duration > 600 and not full_churn:
        raise ValueError('AT-18 runs beyond the 10-minute dev window require an integrator-scheduled gate; no gate is scheduled in this lane')
    out = prepare_output(out)
    nodes = tuple(dict.fromkeys((COMMON, *drill.nodes)))
    round_label = os.environ.get('FIN_LANE', 'gate')
    scratch_root = Path(os.environ.get('FIN_TMP', REPO / '.artifacts/fin/gate')).resolve()
    if not scratch_root.is_relative_to(REPO / '.artifacts/fin'):
        raise ValueError('FIN_TMP must be private to the active worktree')
    scratch = scratch_root/'pytest'/out.name
    if scratch.exists():
        raise ValueError(f'private scratch exists: {scratch}')
    # No xdist: crash drills, process ownership and timings are serial.
    argv = [str(PYTHON), '-m', 'pytest', '-q', '-n', '0', '-p', 'ops.qual.dyn_drills.pytest_plugin',
        '-o', 'addopts=', '-o', 'enable_assertion_pass_hook=true', '-p', 'no:cacheprovider',
        '--tb=short', '--basetemp', str(scratch), *nodes]
    env = dict(os.environ, MESH_DYN_HEAVY='1', PYTHONHASHSEED='0',
        PYTHONPYCACHEPREFIX=str(out/'pycache'),
        M_DYN_REPORT=str(out/'pytest.json'), M_DYN_EVENTS=str(out/'events.jsonl'),
        M_DYN_RULES=json.dumps(drill.rules), M_DYN_AT=drill.at, UV_NO_CACHE='1',
        # The parent alone publishes M bundles. Package fixtures may never publish
        # their own historical evidence when reused inside an M invocation.
        MESH_DYN_WRITE_EVIDENCE='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.update(M_DYN_DURATION=str(duration), M_DYN_BANDWIDTH_TARGET=str(bandwidth_target),
               M_DYN_FULL_CHURN='1' if full_churn else '0')
    write_json(out/'invocation.json', dict(provenance(drill), argv=argv, cwd=str(REPO),
        deterministic_seed=0, timeout_s=drill.timeout_s,
        duration_s=duration if drill.at == 'AT-18' else None,
        bandwidth_target_mbit_s=bandwidth_target if drill.at == 'AT-18' else None))
    started = time.monotonic()
    report, lock, worker, tree = {}, None, None, None
    cleanup = dict(ok=False, complete=False, processes=[], leaked_pids=[], remaining_pids=[],
                   inspection_errors=['cleanup has not completed'])
    error = None
    missing = [path for path in drill.required_paths if not (REPO/path).exists()]
    if missing:
        result = dict(at=drill.at, verdict='NOT RUN', tests=[], collected=0,
            declared_rule_ids=list(drill.rules), test_authority=list(drill.test_authority),
            gaps=[*drill.gaps, 'Missing merged real paths: '+', '.join(missing)],
            error=None, elapsed_s=time.monotonic()-started, worker_pid=None,
            argv=argv, cleanup=cleanup, evidence=str(out), lock_released=False)
        write_json(out/'result.json', result)
        return result
    scratch.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f'{drill.at}: waiting for campaign HEAVY and load <12', flush=True)
        with campaign_scope(round_label+' '+drill.at, hold_s=drill.timeout_s) as lock:
            from datetime import datetime, timezone
            end = datetime.fromtimestamp(lock['planned_end_unix_ns']/1e9, timezone.utc).isoformat()
            print(f"{drill.at}: acquired {lock['owner']}; announced end {end}", flush=True)
            write_json(out/'lock.json', lock)
            env['M_DYN_LOCK_OWNER'] = lock['owner']
            # The shared bound includes collection and exact-PID teardown;
            # reserve 30 seconds for cleanup instead of extending the bound.
            deadline = campaign_deadline(drill.timeout_s, owner=lock['owner'])
            with (out/'pytest.log').open('w') as log:
                worker = subprocess.Popen(argv, cwd=REPO, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                tree = ProcessTree(worker)
                try:
                    tree.start()
                    worker.wait(timeout=max(1, deadline-time.monotonic()-30))
                finally:
                    # Teardown remains inside HEAVY. Each signal checks PID identity.
                    cleanup = tree.finish(worker)
            if (out/'pytest.json').exists():
                report = json.loads((out/'pytest.json').read_text())
            else:
                report = dict(exit_code=worker.returncode, tests=[])
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        report['exit_code'] = 1
    finally:
        if lock is not None:
            write_json(out/'lock.json', lock)
        # Private keys and corpus/setup state are deliberately not public evidence.
        # Only remove a temp tree after every owned child has gone away.
        if cleanup.get('complete') is True and not cleanup['remaining_pids']:
            shutil.rmtree(out/'tmp', ignore_errors=True)
            shutil.rmtree(scratch, ignore_errors=True)
            shutil.rmtree(out/'pycache', ignore_errors=True)
        report.update(cleanup_ok=cleanup['ok'])
        result = dict(at=drill.at, verdict=verdict(report, drill.gaps),
            tests=report.get('tests', []), collected=report.get('collected', 0),
            pytest_exit_code=report.get('exit_code'),
            unclosed_child_pids=report.get('unclosed_child_pids', []),
            declared_rule_ids=list(drill.rules), test_authority=list(drill.test_authority),
            gaps=list(drill.gaps), error=error,
            elapsed_s=time.monotonic()-started, worker_pid=worker.pid if worker else None,
            argv=argv, cleanup=cleanup, evidence=str(out),
            lock_released=bool(lock and lock['released']))
        production_mapping = all(node.startswith('tests/qual/dyn_fin/stage1/test_production.py::')
                                 for node in nodes)
        result.update(evidence_class='production-selector' if production_mapping else 'historical/fixture',
                      acceptance_pass=False)
        if not production_mapping and result['verdict'] == 'PASS':
            result['verdict'] = 'PARTIAL'
            result['gaps'].append('historical fixture driver is not production acceptance')
        if drill.at == 'AT-18':
            from tests.qual.dyn_drills.test_churn import floor_verdict
            heartbeat_path = out/'logical_heartbeats.json'
            heartbeat = json.loads(heartbeat_path.read_text()) if heartbeat_path.exists() else {}
            result['floor_verdict'] = heartbeat.get('floor_verdict', floor_verdict(0, None))
            result['window_floor_verdict'] = heartbeat.get('window_floor_verdict')
            if full_churn and (result['floor_verdict']['verdict'] != 'met' or
                    result['window_floor_verdict'] != 'met'):
                result['verdict'] = 'FAIL'
        write_json(out/'result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--at', help='AT-23, comma-separated IDs, or all')
    parser.add_argument('--gate-catalog', action='store_true', help='write jobs; does not schedule/execute')
    parser.add_argument('--out', type=Path, required=True, help='fresh evidence directory')
    parser.add_argument('--duration', type=float, default=600, help='AT-18 development workload seconds (default 600)')
    parser.add_argument('--bandwidth-target', type=float, default=100, help='AT-18 Mbit/s target; never a cap (C-RC2-50)')
    parser.add_argument('--full-churn', action='store_true', help='scheduled C-RC2-50 two-hour CPU drill (requires --duration 7200)')
    args = parser.parse_args(argv)
    if args.gate_catalog:
        from .support import gate_job_catalog
        out = prepare_output(args.out)
        write_json(out / 'jobs.json', gate_job_catalog())
        return 2
    if not args.at:
        parser.error('--at is required unless --gate-catalog')
    try:
        names = ATS if args.at == 'all' else tuple(dict.fromkeys(args.at.split(',')))
        drills = [load_drill(name.strip()) for name in names]
        if len(drills) == 1:
            results = [run_drill(drills[0], args.out, duration=args.duration, bandwidth_target=args.bandwidth_target,
                                 full_churn=args.full_churn)]
        else:
            if args.full_churn:
                raise ValueError('--full-churn selects AT-18 alone')
            root = prepare_output(args.out)
            results = [run_drill(drill, root/drill.at, duration=args.duration, bandwidth_target=args.bandwidth_target) for drill in drills]
            write_json(root/'results.json', results)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for row in results:
        counts = {outcome: sum(t['outcome'] == outcome for t in row['tests'])
                  for outcome in ('passed', 'failed', 'skipped')}
        floor = f" floor_verdict={json.dumps(row['floor_verdict'], ensure_ascii=False)}" if 'floor_verdict' in row else ''
        print(f"{row['at']:7} {row['verdict']:8} {counts} {row['elapsed_s']:.1f}s {row['evidence']}{floor}")
    return 1 if any(r['verdict'] == 'FAIL' for r in results) else (
        2 if any(r['verdict'] != 'PASS' for r in results) else 0)


if __name__ == '__main__':
    raise SystemExit(main())
