"""Installed elected inputs -> fixed isolated native fold observation.

The original recipient policy bounds this computation. It grants no fold
assignment, numerical certification, W6 signature, publication or install.
The complete original elected source is repeated at every worker boundary.
"""
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import stat
import threading
import time

from mesh.control.native_worker_policy import worker
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


class NativeFoldWorkerExecution:
    """One observation in the same local slot used by native training replay.

Callers must supply the SAME private scratch root as NativeWorkerExecution
for a recipient. Neither a claimant factory nor a result is accepted here.
Ordinary owner/FAA mounts remain independently guarded.
"""
    def __init__(self, source, *, scratch):
        from mesh.runtime.fleet_native_fold_source import RankNativeFoldSource
        from mesh.runtime.fleet_native_fold_worker import NativeFoldReplayWorker
        require(type(source) is RankNativeFoldSource, D.REFUSED_BINDING)
        self.source, self.budget = source, source.budget
        self.fleet = source.fleet
        run = deepcopy(self.fleet.run)
        self._run_bytes = source.inputs.run
        require(type(self._run_bytes) is bytes and cbor.encode(run) == self._run_bytes, D.REFUSED_BINDING)
        self.subject = tuple(self.fleet.client.context[k] for k in ('participant_id', 'incarnation'))
        require(type(self.subject[1]) is int, D.REFUSED_BINDING)
        self.recipient = worker(run, *self.subject)
        require(source.replay['capacity_class'] == self.recipient['capacity_class'] and
            (source.replay['participant_id'], source.replay['incarnation']) != self.subject,
            D.REFUSED_ROLE)
        self.manifest = source.manifest
        self.digest = ids.sha256(self.manifest)
        self._expiry = source.inputs.original_expiry_unix_ms
        self._closed, self._entered = False, False
        self._lock = threading.Lock()
        self._close_lock = threading.RLock()
        self.slot, self.worker = None, None
        require(time.monotonic() < self.budget.deadline <= time.monotonic()+
            run['limits']['active_workflow_budget_ms']/1000, D.REFUSED_DEADLINE)
        self.recheck()
        root = Path(scratch).resolve()
        private = os.environ.get('FIN_TMP')
        require(type(private) is str and (root == Path(private).resolve() or
            Path(private).resolve() in root.parents), D.REFUSED_POLICY)
        require(self.recipient['max_scratch_bytes'] > 8192, D.REFUSED_LIMIT)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            # The original training replay uses this exact file/lock. A fold
            # cannot admit a concurrent second replay into that same slot.
            self.slot = os.open(root/'slot', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            info = os.fstat(self.slot)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 4096,
                D.REFUSED_LIMIT)
            try:fcntl.flock(self.slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                require(False, D.RETRY_UNAVAILABLE, 'the original native worker slot is already occupied')
            jobs = root/'jobs'
            require(not jobs.is_symlink() and {p.name for p in root.iterdir()} <= {'slot', 'jobs'},
                D.REFUSED_STATE)
            jobs.mkdir(mode=0o700, exist_ok=True)
            require(not any(jobs.iterdir()), D.UNKNOWN_COMMIT,
                'retain unreconciled native worker scratch')
            self.worker = NativeFoldReplayWorker(self.recipient['capacity_class'], scratch=jobs,
                max_bytes=self.recipient['max_scratch_bytes']-8192,
                max_memory_bytes=self.recipient['max_memory_bytes'],
                max_cpu_seconds=self.recipient['max_cpu_seconds'])
            self.worker.local_recheck = self._bound
        except BaseException:
            if self.slot is not None:
                os.close(self.slot)
                self.slot = None
            raise

    def _bound(self):
        self.budget.check()
        # Python equality aliases boolean and integer policy coordinates.
        # The installed verifier must retain the exact signed representation.
        try:
            run_bytes = cbor.encode(self.fleet.run)
        except cbor.CanonicalError as exc:
            raise DynError(D.REFUSED_BINDING, 'original worker run changed') from exc
        require(not self._closed and self.source.fleet is self.fleet and
            self.source.budget is self.budget and run_bytes == self._run_bytes == self.source.inputs.run and
            type(self.fleet.client.context['incarnation']) is int and
            tuple(self.fleet.client.context[k] for k in ('participant_id', 'incarnation')) == self.subject and
            cbor.encode(worker(self.fleet.run, *self.subject)) == cbor.encode(self.recipient) and
            self.source.manifest == self.manifest and ids.sha256(self.manifest) == self.digest,
            D.REFUSED_BINDING)
        require(self.source.inputs.original_expiry_unix_ms == self._expiry and
            time.time_ns()//1_000_000 < self._expiry,
            D.REFUSED_DEADLINE)

    def recheck(self):
        self._bound()
        self.source.check()
        self._bound()

    def run(self):
        from mesh.runtime.fleet_native_fold_worker import (
            FACTORIES, NativeFoldObservation, NativeFoldReplayWorker)
        require(self._lock.acquire(blocking=False), D.RETRY_UNAVAILABLE)
        try:
            require(not self._entered, D.REFUSED_REPLAY,
                'a completed or refused observation cannot restart device math')
            self._entered = True
            require(type(self.worker) is NativeFoldReplayWorker and self.worker.isolated is True and
                self.worker.factory == FACTORIES[self.recipient['capacity_class']] and
                (self.worker.max_bytes, self.worker.memory, self.worker.cpu) ==
                (self.recipient['max_scratch_bytes']-8192, self.recipient['max_memory_bytes'],
                    self.recipient['max_cpu_seconds']), D.REFUSED_POLICY)
            self.recheck()
            result = self.worker.run(self.manifest, self.source.read, deadline=self.budget.deadline,
                cancel=self.budget.cancel, recheck=self.recheck)
            self.recheck()
            require(type(result) is NativeFoldObservation and result.input_digest == self.digest,
                D.REFUSED_DIGEST)
            return result
        finally:self._lock.release()

    def close(self):
        # Keep the file lease until the original worker has reaped its group.
        # close can interrupt run; it does not borrow run's long-held lock.
        with self._close_lock:
            if self._closed and self.slot is None:return
            self._closed = True
            # A failed stop keeps the original slot held and close retryable.
            # No successor can allocate a second replica while reap is unsure.
            if self.worker is not None:self.worker.stop()
            if self.slot is not None:
                os.close(self.slot)
                self.slot = None
