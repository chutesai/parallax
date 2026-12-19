"""Fresh-process CPU execution with bounded files, deadline and exact-PID cleanup.

The backend import is trusted local configuration supplied by backendmount/LT;
it is never taken from network work. The child has no store, signing key,
original vector, completion callback or publication/install API.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

from mesh.control.services.verifier import require
from mesh.runtime.fleet_verify import (CanonicalVerificationResult,
    VerificationWork, _deadline, _digest)
from mesh.runtime.verify.recompute import CpuTrainerBackend
from mesh.wire import cbor
from mesh.wire import envelope
from mesh.control import schema as S
from mesh.wire.status import DynError, DynStatus as D


# Apply limits and parent-death supervision BEFORE importing the numerical
# module. This tiny bootstrap has no credentials, signing or store capability.
_BOOTSTRAP = '''
import os, resource, runpy, sys, threading, time
parent, cpu, memory, scratch = map(int, sys.argv[1:5])
sys.argv = ['mesh.runtime.verify.worker', *sys.argv[5:]]
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (scratch, scratch))
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
if sys.platform == 'linux':
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    import ctypes, signal
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0:
        os._exit(70)
# Darwin rejects a finite DATA limit above its undocumented kernel ceiling;
# RSS is supervised below on that platform instead of claiming an AS sandbox.
def watch():
    while True:
        used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != 'darwin':
            used *= 1024
        if os.getppid() != parent or used > memory:
            os._exit(70)
        time.sleep(.02)
threading.Thread(target=watch, daemon=True).start()
if os.getppid() != parent:
    os._exit(70)
runpy.run_module('mesh.runtime.verify.worker', run_name='__main__')
'''


class IsolatedCpuWorker:
    def __init__(self, backend, *, scratch, max_input_bytes, max_result_bytes, max_workers=1,
                 max_cpu_seconds=30, max_memory_bytes=2 << 30, max_scratch_bytes=8 << 20):
        require(type(backend) is str and backend.count(':') == 1, D.REFUSED_POLICY)
        require(all(type(x) is int and x > 0 for x in
                    (max_input_bytes, max_result_bytes, max_workers, max_cpu_seconds,
                     max_memory_bytes, max_scratch_bytes)), D.REFUSED_LIMIT)
        require(max_scratch_bytes >= max_input_bytes + max_result_bytes, D.REFUSED_LIMIT)
        self.backend, self.scratch = backend, Path(scratch).resolve()
        require(bool(os.environ.get('FIN_TMP')), D.MISSING_FIELD, 'private FIN_TMP required')
        root = Path(os.environ['FIN_TMP']).resolve()
        require(self.scratch == root or root in self.scratch.parents, D.REFUSED_POLICY,
                'worker scratch must be private FIN_TMP')
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.input_limit, self.result_limit, self.max_workers = max_input_bytes, max_result_bytes, max_workers
        self.cpu_limit, self.memory_limit, self.scratch_limit = max_cpu_seconds, max_memory_bytes, max_scratch_bytes
        # Polling can reap a child too. Serialize every poll/signal/wait so stop
        # and run's finally cannot signal an ID another thread has released.
        self._lock, self._active = threading.RLock(), {}
        self._cancelled = set()
        self._stopped = False

    def _signal(self, proc, sig):
        with self._lock:
            if proc.poll() is not None:
                return
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                if proc.poll() is None:
                    proc.send_signal(sig)

    def _reap(self, proc):
        # The process starts a fresh session: this exact owned process group
        # also covers any kernel child. Never signal by a process-name pattern.
        with self._lock:
            if proc.poll() is not None:
                return
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._signal(proc, signal.SIGKILL)
                proc.wait()
            # A successful wait releases the pid/pgid. No signal is safe after
            # that point, including a repeated stop/finally cleanup invocation.

    def cancel(self, participant_id, incarnation):
        with self._lock:
            self._cancelled.add((participant_id, incarnation))
            for proc, identities in self._active.values():
                if (participant_id, incarnation) in identities:
                    self._reap(proc)

    def stop(self):
        with self._lock:
            self._stopped = True
            for proc, _ in self._active.values():
                self._reap(proc)

    def check_current(self, work):
        a = cbor.decode(work.assignment)
        identities = {(a['participant_id'], a['incarnation']), (a['verifier_pid'], a['verifier_inc'])}
        with self._lock:
            require(not self._stopped and not (identities & self._cancelled), D.REVOKED)

    @contextmanager
    def completion_guard(self, work):
        # cancel() is a synchronous publication fence: any completion already
        # in progress finishes before it returns; none may begin afterwards.
        with self._lock:
            self.check_current(work)
            yield

    def run(self, work, policy, *, deadline):
        _deadline(deadline)
        a = work.validate(policy)
        payload = cbor.encode(dict(work=dict(assignment=work.assignment, original_range=work.original_range,
            duplicate_range=work.duplicate_range, accepted_state=work.accepted_state,
            evidence=work.evidence, authorization=work.authorization), signed_run=policy.signed_run,
            run_bytes=policy.run_bytes, control_pubkey=policy.control_pubkey,
            result_limit=self.result_limit), max_size=self.input_limit)
        identities = {(a['participant_id'], a['incarnation']), (a['verifier_pid'], a['verifier_inc'])}
        proc = None
        with tempfile.TemporaryDirectory(prefix='worker-', dir=self.scratch) as directory:
            root = Path(directory)
            source, target = root / 'input.cbor', root / 'result.cbor'
            source.write_bytes(payload)
            # No inherited credential environment. CPU libraries cannot discover
            # an accelerator through these settings; the adapter checks devices.
            env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'PYTHONPATH') if k in os.environ}
            env.update(TMPDIR=str(root), TMP=str(root), TEMP=str(root), CUDA_VISIBLE_DEVICES='',
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1', MESH_DYN_WRITE_EVIDENCE='0')
            try:
                with self._lock:
                    require(len(self._active) < self.max_workers, D.RETRY_UNAVAILABLE)
                    require(not self._stopped and not (identities & self._cancelled), D.REVOKED)
                    _deadline(deadline)
                    proc = subprocess.Popen([sys.executable, '-c', _BOOTSTRAP,
                        str(os.getpid()), str(min(self.cpu_limit, max(1, math.ceil(deadline-time.monotonic())))),
                        str(self.memory_limit), str(self.scratch_limit),
                        '--backend', self.backend, '--input', str(source), '--output', str(target),
                        '--input-limit', str(self.input_limit)], stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, start_new_session=True)
                    self._active[proc.pid] = (proc, identities)
                while True:
                    with self._lock:
                        running = proc.poll() is None
                    if not running:
                        break
                    files = list(root.iterdir())
                    require(len(files) <= 64 and all(p.is_file() and not p.is_symlink() for p in files)
                            and sum(p.stat().st_size for p in files) <= self.scratch_limit,
                            D.REFUSED_LIMIT, 'worker scratch exceeded')
                    _deadline(deadline)
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
                _deadline(deadline)
                require(target.exists() and target.stat().st_size <= self.result_limit,
                        D.REFUSED_STATE, 'worker exited without bounded result')
                response = cbor.decode(target.read_bytes(), max_size=self.result_limit)
                require(type(response) is dict and set(response) == {'status', 'result'}, D.RECORD_REJECTED)
                try:
                    require(type(response['status']) is int, D.RECORD_REJECTED)
                    status = D(response['status'])
                except ValueError as exc:
                    raise DynError(D.RECORD_REJECTED, 'unknown worker status') from exc
                require(status == D.OK, status, 'CPU worker refused')
                require(proc.returncode == 0, D.REFUSED_STATE, 'worker abnormal exit')
                result = CanonicalVerificationResult(response['result'], proc.pid)
                result.validate(work, policy)
                with self._lock:
                    require(not self._stopped and not (identities & self._cancelled), D.REFUSED_STATE,
                            'cancelled worker cannot release a result')
                    return result
            except cbor.CanonicalError as exc:
                raise DynError(D[exc.status], str(exc)) from exc
            finally:
                if proc is not None:
                    self._reap(proc)
                    with self._lock:
                        self._active.pop(proc.pid, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input-limit', type=int, required=True)
    args = parser.parse_args()
    limit = 4096
    try:
        require(0 < args.input.stat().st_size <= args.input_limit, D.REFUSED_LIMIT)
        request = cbor.decode(args.input.read_bytes(), max_size=args.input_limit)
        limit = request['result_limit']
        work = VerificationWork(**request['work'])
        from types import SimpleNamespace
        signed = envelope.verify('run-object', request['signed_run'], request['control_pubkey'])
        require(signed.body_bytes == request['run_bytes'], D.REFUSED_POLICY)
        policy = SimpleNamespace(signed_run=request['signed_run'], run=S.RUN_OBJECTS.decode(signed.body_bytes))
        work.validate(policy)
        module, factory = args.backend.split(':')
        backend = getattr(importlib.import_module(module), factory)()
        require(isinstance(backend, CpuTrainerBackend), D.REFUSED_POLICY)
        contribution, vector = backend.recompute(work, limit=limit)
        result = cbor.encode(dict(v=1, work_digest=_digest(work.encode()), run_digest=_digest(policy.signed_run),
            contribution=contribution, vector=vector), max_size=limit)
        response = dict(status=int(D.OK), result=result)
    except cbor.CanonicalError as exc:
        response = dict(status=int(D[exc.status]), result=b'')
    except DynError as exc:
        response = dict(status=int(exc.status), result=b'')
    except Exception:
        # Kernel/import failures expose no input bytes, paths, keys or tracebacks.
        response = dict(status=int(D.REFUSED_STATE), result=b'')
    args.output.write_bytes(cbor.encode(response, max_size=limit))
    return 0 if response['status'] == int(D.OK) else 1


if __name__ == '__main__':
    raise SystemExit(main())
