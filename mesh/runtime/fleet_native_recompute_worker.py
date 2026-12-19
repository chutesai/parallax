"""Bounded fresh-process native replay, with no credentials or fleet effects.

The fixed installed factories restore real native model/optimizer/owner state.
Parent source checks run before staging, throughout execution and before result
release under one deadline. These checks and the computed output are NOT a
numerical-work acceptance policy. Productive import remains a separate CAS.
"""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import importlib
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_recompute import RESULT_TYPES
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


FACTORIES = {'spark-gb10-128':'mesh.runtime.fleet_native_recompute_factories:spark',
    'm5max-128':'mesh.runtime.fleet_native_recompute_factories:mlx'}
MAX_OBJECT = 16 << 20
MAX_FILES = 300_000
RESULT_BYTES = 4096
CONTROLLER_MEMORY = 32 << 20

# Native devices reserve large virtual address ranges; RLIMIT_AS would reject
# legitimate CUDA initialization. Physical device/host guards remain inside
# the ORIGINAL factories, with an additional process RSS watchdog here. The
# hardware launcher must retain its containing memory-capped scope as well.
CHILD_BOOTSTRAP = '''
import os, resource, runpy, sys, threading, time
parent, memory = map(int, sys.argv[1:3])
sys.argv = ['mesh.runtime.fleet_native_recompute_worker', *sys.argv[3:]]
if sys.platform == 'linux':
 import ctypes, signal
 if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0: os._exit(70)
def watch():
 while True:
  rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  if sys.platform != 'darwin': rss *= 1024
  if os.getppid() != parent or rss > memory: os._exit(70)
  time.sleep(.02)
threading.Thread(target=watch, daemon=True).start()
if os.getppid() != parent: os._exit(70)
# Both fixed workers run under -I. Resolve the package that launched this
# controller, including its private runtime libraries, before the entry point.
# The parent supplies its own module location when it constructs this code.
sys.path.insert(0, INSTALLED_SOURCE)
import mesh
if os.path.realpath(mesh.__file__) != os.path.join(INSTALLED_SOURCE, 'mesh', '__init__.py'): os._exit(70)
runpy.run_module('mesh.runtime.fleet_native_recompute_worker', run_name='__main__')
'''.replace('INSTALLED_SOURCE', repr(str(Path(__file__).resolve().parents[2])))


# The group leader runs ONLY this small standard-library controller. Native
# math/imports run in its child, so a device call holding the GIL cannot block
# the leader's parent-death handler. Keep the leader alive until exact teardown
# even if the numerical child crashes or publishes a result.
BOOTSTRAP = '''
import os, resource, signal, subprocess, sys, time
parent, cpu, memory, filecap = map(int, sys.argv[1:5])
arguments = sys.argv[5:]
child = None
stopping = False
def abort_group():
 if os.getpgrp() == os.getpid(): os.killpg(os.getpid(), signal.SIGKILL)
 os._exit(70)
def terminate(signum, frame):
 global stopping
 if os.getppid() != parent: abort_group()
 # Never wait inside a signal handler: it may interrupt Popen.poll while
 # that same thread owns Popen's non-reentrant wait lock.
 stopping = True
signal.signal(signal.SIGTERM, terminate)
if sys.platform == 'linux':
 import ctypes
 if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0: abort_group()
 if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0: abort_group()
if os.getppid() != parent: abort_group()
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (filecap, filecap))
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
child = subprocess.Popen([sys.executable, *(['-I'] if sys.flags.isolated else []),
 '-B', '-c', CHILD_CODE, str(os.getpid()), str(memory - CONTROLLER_RESERVE), *arguments],
 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
failed = os.path.join(arguments[1], 'failed')
while True:
 if os.getppid() != parent: abort_group()
 rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if sys.platform != 'darwin': rss *= 1024
 if rss > CONTROLLER_RESERVE: abort_group()
 if stopping:
  signal.signal(signal.SIGTERM, signal.SIG_IGN)
  # The owner signalled this whole still-owned group. Also cover a child
  # created concurrently with that first signal, while its handle is owned.
  if child.poll() is None: child.send_signal(signal.SIGTERM)
  child.wait()
  while True:
   try: os.waitpid(-1, 0)
   except ChildProcessError: break
  os._exit(70)
 if child.poll() is not None and not os.path.exists(failed):
  with open(failed, 'xb') as stream: stream.write(b'1')
 time.sleep(.02)
'''.replace('CHILD_CODE', repr(CHILD_BOOTSTRAP)).replace('CONTROLLER_RESERVE', str(CONTROLLER_MEMORY))


def object_name(cid):
    require(ids.is_cid(cid), D.REFUSED_BINDING)
    return cid[len(ids.CID_PREFIX):].hex()


def read_object(root, cid):
    target = root / object_name(cid)
    # Never follow a child-created link into another run or a live journal.
    with open(target, 'rb', opener=lambda path, flags:os.open(path, flags | os.O_NOFOLLOW)) as f:
        info = os.fstat(f.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= MAX_OBJECT,
            D.REFUSED_LIMIT)
        raw = f.read(MAX_OBJECT + 1)
    require(0 < len(raw) <= MAX_OBJECT and ids.cid(raw) == cid, D.REFUSED_DIGEST)
    return raw


@contextmanager
def publication_guard(root, budget, *, write=False):
    """Serialize the original atomic result rename with full scratch scans.

    Reuse the immutable job file as the local lock inode: no extra authority,
    scratch allowance or file name is introduced. Every original aggregate,
    link, file-count and result check remains inside the scanner's read lock.
    """
    budget.check()
    with open(root/'job', 'rb', opener=lambda path, flags:os.open(path, flags | os.O_NOFOLLOW)) as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
            0 < info.st_size <= MAX_OBJECT, D.REFUSED_STATE)
        while True:
            budget.check()
            try:
                fcntl.flock(stream.fileno(), (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if budget.cancel is not None:budget.cancel.wait(min(.01, max(0, budget.deadline-time.monotonic())))
                else:time.sleep(min(.01, max(0, budget.deadline-time.monotonic())))
        try:
            budget.check()
            yield
        finally:fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class NativeReplayWorker:
    """One owned process at a time; stop is a synchronous result-release fence.

    ``factory`` is trusted LOCAL composition, never taken from a job or wire.
    The default factory is fixed by capacity class. An explicit local factory
    is useful for CPU tensor tests; it grants no native qualification.
    """
    def __init__(self, capacity_class, *, scratch, max_bytes, max_memory_bytes,
                 max_cpu_seconds, factory=None):
        require(capacity_class in FACTORIES and all(type(n) is int and n > 0 for n in
            (max_bytes, max_memory_bytes, max_cpu_seconds)) and max_bytes <= 80 << 30 and
            max_memory_bytes > CONTROLLER_MEMORY, D.REFUSED_LIMIT)
        self.factory = FACTORIES[capacity_class] if factory is None else factory
        self.isolated = factory is None
        require(type(self.factory) is str and len(self.factory) < 256 and self.factory.count(':') == 1 and
            all(p.isidentifier() for p in self.factory.replace(':','.').split('.')), D.REFUSED_POLICY)
        self.capacity_class = capacity_class
        private = os.environ.get('FIN_TMP')
        require(type(private) is str and bool(private), D.MISSING_FIELD)
        self.scratch, root = Path(scratch).resolve(), Path(private).resolve()
        require(self.scratch == root or root in self.scratch.parents, D.REFUSED_POLICY)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.max_bytes, self.memory, self.cpu = max_bytes, max_memory_bytes, max_cpu_seconds
        self.lock, self.active, self.closed = threading.RLock(), None, False

    def _terminate(self, proc):
        # Every signal/wait/poll shares this lock with stop. Never signal a PID
        # after Popen has reaped it and released its process-group identity.
        with self.lock:
            if proc.poll() is not None:
                return
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=1)
                    return
                except subprocess.TimeoutExpired:
                    continue
            proc.wait()

    def stop(self):
        with self.lock:
            self.closed = True
            if self.active is not None:
                self._terminate(self.active)

    result_bytes = RESULT_BYTES
    runtime_files = 1024

    def bootstrap(self):
        return BOOTSTRAP

    def job(self, manifest, objects, check):
        job = unpack(manifest)
        require(type(job) is dict and type(job.get('v')) is int and job['v'] in (1, 2, 3) and
            job.get('capacity_class') == self.capacity_class and 'factory' not in job and
            'result' not in job and 'after' not in job and type(job.get('objects')) is tuple and
            len(job['objects']) <= MAX_FILES and all(ids.is_cid(cid) for cid in job['objects']) and
            len(set(job['objects'])) == len(job['objects']), D.REFUSED_BINDING)
        if job['v'] in (2, 3):
            from mesh.runtime.fleet_native_recompute_factories import input_fields
            input_fields(job)
        return job

    def input_objects(self, job, objects, check, local):
        for cid in job['objects']:
            check()
            yield cid, objects(cid)

    def result(self, value, root, check):
        from mesh.runtime.fleet_native_recompute import decode_result
        return decode_result(value)

    def run(self, manifest, objects, *, deadline, cancel, recheck):
        require(type(manifest) is bytes and 0 < len(manifest) <= MAX_OBJECT and
            callable(objects) and callable(recheck), D.REFUSED_BINDING)
        budget = ReadBudget(deadline, cancel)
        def local():
            budget.check()
            with self.lock:
                require(not self.closed, D.REVOKED)

        def check():
            local()
            recheck()
            budget.check()
        check()
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '') if self.capacity_class == 'spark-gb10-128' else ''
        require(not visible or (visible.isascii() and visible.isdecimal()), D.REFUSED_POLICY,
                'isolated Spark worker requires the rank single-device allocation')
        job = self.job(manifest, objects, check)
        proc, completed = None, None
        with tempfile.TemporaryDirectory(prefix='native-replay-', dir=self.scratch) as directory:
            root = Path(directory)
            # Retain only the predecessor and original inputs in the child.
            # The trainer's observed result and credentials never cross here.
            used = len(manifest)
            require(used <= self.max_bytes, D.REFUSED_LIMIT)
            with (root/'job').open('xb') as f:
                f.write(manifest)
                f.flush(); os.fsync(f.fileno())
            from mesh.runtime.fleet_native_worker_execution import NativeWorkerExecution
            source = getattr(objects, '__self__', None)
            if (type(source) is NativeWorkerExecution and source.worker is self
                    and objects == source._grouped_read and recheck == source.recheck):
                inputs = source.staged_inputs(job, local)
            else:
                inputs = self.input_objects(job, objects, check, local)
            for cid, raw in inputs:
                require(type(raw) is bytes and 0 < len(raw) <= MAX_OBJECT and ids.cid(raw) == cid,
                    D.REFUSED_DIGEST)
                used += len(raw)
                require(used <= self.max_bytes, D.REFUSED_LIMIT)
                with (root/object_name(cid)).open('xb') as f:
                    f.write(raw)
                    f.flush(); os.fsync(f.fileno())
            check()
            runtime = root/'runtime'
            runtime.mkdir(mode=0o700)
            env = {k:os.environ[k] for k in ('PATH','SYSTEMROOT','PYTHONPATH') if k in os.environ}
            env.update(CUDA_VISIBLE_DEVICES=visible, TMPDIR=str(runtime), TMP=str(runtime), TEMP=str(runtime), FIN_TMP=str(root),
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1', MESH_DYN_WRITE_EVIDENCE='0',
                TORCHINDUCTOR_CACHE_DIR=str(runtime/'inductor'),TRITON_CACHE_DIR=str(runtime/'triton'),
                XDG_CACHE_HOME=str(runtime/'cache'))
            if self.capacity_class == 'spark-gb10-128':
                # These are the two image-owned inputs installed by the Spark Dockerfile.
                # The kernel loader verifies the resolved CUDA version and CUTLASS headers.
                env.update(CUDA_HOME='/usr/local/cuda', MESH_CUTLASS_DIR='/opt/parallax/share/cutlass',
                           TORCH_EXTENSIONS_DIR=str(runtime/'torch-extensions'),
                           CUDA_CACHE_PATH=str(runtime/'cuda-cache'))
            elif self.capacity_class == 'm5max-128':
                env['MLX_ENABLE_TF32'] = '0'
            input_names = {object_name(cid) for cid in job['objects']}
            def scratch_check():
                with publication_guard(root, budget):
                    entries = list(root.iterdir())
                    temporary = []
                    for path in runtime.rglob('*'):
                        temporary.append(path)
                        require(len(temporary) <= self.runtime_files, D.REFUSED_LIMIT)
                    require(len(entries) <= len(job['objects'])+4+int((root/'failed').exists()) and all(
                        not p.is_symlink() and (p.is_file() or p == runtime and p.is_dir()) for p in entries) and
                        all(p.name in {'job','result','result.tmp','runtime','failed'} or p.name in input_names or
                            p.name.startswith('native-gloo-') for p in entries) and
                        all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in temporary) and
                        sum(p.stat().st_size for p in [*entries,*temporary] if p.is_file()) <=
                            self.max_bytes+self.result_bytes+4096, D.REFUSED_LIMIT)
            # The child sees only the installed rank device. Rank IPC, credentials
            # and ambient compiler/toolkit selectors stay outside its environment.
            try:
                # A live source check can wait on a remote peer. Stop must be
                # able to fence this slot while that original check is pending.
                with self.lock:
                    require(not self.closed and self.active is None, D.RETRY_UNAVAILABLE)
                check()
                with self.lock:
                    local()
                    require(self.active is None, D.RETRY_UNAVAILABLE)
                    proc = subprocess.Popen([sys.executable,*(['-I'] if self.isolated else []),'-B','-c',self.bootstrap(),
                        str(os.getpid()), str(min(self.cpu,max(1,math.ceil(deadline-time.monotonic())))),
                        str(self.memory),str(max(MAX_OBJECT,self.result_bytes)),
                        self.factory,str(root),ids.sha256(manifest).hex(),str(deadline)],
                        env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,start_new_session=True)
                    self.active = proc
                while True:
                    check()
                    with self.lock:
                        running = proc.poll() is None
                    # The controller keeps the process-group leader alive
                    # after the numerical child writes its result. Reap the entire owned group
                    # before releasing anything, while its identity cannot be
                    # recycled. An exited leader is never a valid response.
                    if (root/'result').exists() or (root/'failed').exists() or not running:
                        break
                    # Staging is immutable; only one bounded output may be
                    # added outside the separately bounded runtime scratch.
                    scratch_check()
                    if cancel is not None:
                        cancel.wait(min(.02,max(0,deadline-time.monotonic())))
                    else:
                        time.sleep(min(.02,max(0,deadline-time.monotonic())))
                check()
                # Result publication can race the last active poll. Include
                # every final cache/input/result byte BEFORE accepting it;
                # a fast writer cannot escape the original aggregate cap.
                scratch_check()
                target = root/'result'
                require(not (root/'failed').exists() and target.exists() and not target.is_symlink() and
                    stat.S_ISREG(target.stat().st_mode) and target.stat().st_nlink == 1 and
                    0 < target.stat().st_size <= self.result_bytes, D.REFUSED_STATE,
                    'native worker exited without a bounded readback')
                with open(target,'rb',opener=lambda path,flags:os.open(path,flags | os.O_NOFOLLOW)) as f:
                    response = unpack(f.read(self.result_bytes+1))
                require(type(response) is dict and set(response) == {'status','result','job'} and
                    type(response['status']) is int and response['job'] == ids.sha256(manifest), D.REFUSED_DIGEST)
                try:
                    status = D(response['status'])
                except ValueError as exc:
                    raise DynError(D.RECORD_REJECTED) from exc
                require(status == D.OK, status, 'native replay refused')
                with self.lock:
                    local()
                    require(proc.poll() is None, D.REFUSED_STATE)
                result = self.result(response['result'], root, check)
                check()
                with self.lock:
                    local()
                    completed = result
            finally:
                if proc is not None:
                    self._terminate(proc)
                    with self.lock:
                        if self.active is proc:
                            self.active = None
        # Teardown and even temporary-directory removal belong to the original
        # operation. A stop, cancellation, source loss or expiry during either
        # boundary must still win BEFORE the computed observation is released.
        check()
        with self.lock:
            local()
            require(completed is not None, D.REFUSED_STATE)
            return completed


def main():
    factory, directory, digest, deadline = sys.argv[1:]
    root, deadline = Path(directory), float(deadline)
    budget = ReadBudget(deadline, None)
    def terminate(signum, frame):
        # The parent signals this still-owned process GROUP first. Reap any
        # ordinary compiler/kernel children before releasing its leader PID.
        # Parent escalates the same group after one second if a child stalls.
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        while True:
            try:
                os.waitpid(-1,0)
            except ChildProcessError:
                raise SystemExit(1)
    signal.signal(signal.SIGTERM,terminate)
    result, status, job_digest = b'', D.REFUSED_STATE, bytes.fromhex(digest)
    try:
        budget.check()
        target = root/'job'
        require(target.is_file() and not target.is_symlink() and 0 < target.stat().st_size <= MAX_OBJECT,
            D.REFUSED_LIMIT)
        raw = target.read_bytes()
        require(ids.sha256(raw) == job_digest, D.REFUSED_DIGEST)
        job = unpack(raw)
        module, function = factory.split(':')
        from mesh.runtime.fleet_native_worker_files import file_scope
        with file_scope(root, budget):
            computed = getattr(importlib.import_module(module), function)(job,
                read=lambda cid:read_object(root,cid), boundary=budget.check, root=root)
        require(type(computed) in RESULT_TYPES, D.REFUSED_BINDING)
        result = asdict(computed.validate())
        budget.check()
        status = D.OK
    except DynError as exc:
        status = exc.status
    except Exception:
        # Imports/kernels cannot expose paths, checkpoints or private material.
        status = D.REFUSED_STATE
    raw = pack(dict(status=int(status),result=result,job=job_digest))
    require(len(raw) <= RESULT_BYTES,D.REFUSED_LIMIT)
    with publication_guard(root, budget, write=True):
        with (root/'result.tmp').open('xb') as f:
            f.write(raw)
            f.flush(); os.fsync(f.fileno())
        os.replace(root/'result.tmp',root/'result')
    # Parent closes this exact process group in its finally block. Keeping
    # the leader alive also covers compiler/kernel children after computation;
    # never release its PID and then try to signal a recycled group identity.
    while time.monotonic() < deadline:
        time.sleep(.02)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
