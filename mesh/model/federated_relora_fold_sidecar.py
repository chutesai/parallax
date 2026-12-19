"""Fold sidecar: the owner fold's TAIL in a separate PROCESS (r34, 2026-09-21).

Why a process, not the WP1 thread (mesh/model/federated_relora_fold_pipeline.py):
the tail (requantize the master snapshots to ternary codes + alphas, encode the
state patch) is CPU Python + torch on snapshots; on a thread it still holds the
GIL between kernels and competes with the training thread's own host work. A
process removes that contention entirely; the trainer keeps only submit (a
hand-off of already-snapshotted CPU tensors) and the model-safe commit.

Transport (review round 1): NOT ``multiprocessing`` spawn/fork. Spawn re-imports
the trainer's ``__main__`` (whose top level selects the CUDA device) and fork
inherits a live CUDA context. The sidecar is an explicit ``python -m
mesh.model.federated_relora_fold_sidecar`` child with ``CUDA_VISIBLE_DEVICES``
emptied, talking length-prefixed pickle frames over its stdin/stdout pipes. It
imports nothing of the trainer script; EOF on stdin (parent gone) ends it.

Contract: identical to ``FoldPipeline`` (FIFO, one ticket per key, immutable
base versions, bounded staleness, ``take`` hands each ticket out once, failure
poisons the pipeline and the controller folds synchronously from then on) plus:
  * ``submit(..., job=(name, inputs))``: a PICKLABLE job = a registered pure
    function name + its inputs dataclass, attached under the submission lock.
    Registered jobs run in the sidecar; a closure submit runs on the dispatcher
    thread exactly like WP1, so every existing call site keeps working.
  * deadlines: a startup handshake (``start_timeout_s``) and a per-job deadline
    (MESH_FEDERATED_RELORA_FOLD_SIDECAR_JOB_TIMEOUT_S, default 600 s). Expiry
    kills the child, poisons the pipeline and errors the ticket: an alive but
    silent child can never wedge the fold lane.
  * determinism: each job carries the parent's intra-op thread count and the
    child applies it before computing, so reductions match the in-thread tail.
  * teardown is idempotent: ``close`` drains best effort, sends the stop frame,
    joins, kills on timeout, joins again, closes the pipes.
Selected by MESH_FEDERATED_RELORA_FOLD_SIDECAR=1 at controller construction.
"""
from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from mesh.model.federated_relora_fold_pipeline import (
    FoldPipeline,
    FoldPipelineClosed,
    FoldPipelineFailed,
    FoldTicket,
)

__all__ = ["FoldSidecarPipeline", "JOB_REGISTRY", "sidecar_main"]

# job name -> (module, attribute) of a PURE function ``fn(inputs) -> result``.
JOB_REGISTRY: dict[str, tuple[str, str]] = {
    "fold_tail": ("mesh.model.federated_relora_async", "_compute_fold_tail"),
    # r37 A3: the fold ADMIT classification (manifests + ledger snapshot in, an ordered
    # decision plan out). No payloads, no tensors -- see federated_relora_admit.py.
    "fold_admit": ("mesh.model.federated_relora_admit", "classify_admit_job"),
}

_HEAD = struct.Struct("!Q")


def _frame_bytes(obj) -> bytes:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return _HEAD.pack(len(payload)) + payload


def _write_bytes(stream, data: bytes) -> int:
    stream.write(data)
    stream.flush()
    return len(data)


def _write_frame(stream, obj) -> int:
    return _write_bytes(stream, _frame_bytes(obj))


def _read_exact(stream, n: int) -> bytes | None:
    chunks, got = [], 0
    while got < n:
        piece = stream.read(n - got)
        if not piece:
            return None
        chunks.append(piece)
        got += len(piece)
    return b"".join(chunks)


def _read_frame(stream):
    obj, _n = _read_frame_sized(stream)
    return obj


def _read_frame_sized(stream):
    """(frame, wire bytes) or (None, 0) at EOF."""
    head = _read_exact(stream, _HEAD.size)
    if head is None:
        return None, 0
    (n,) = _HEAD.unpack(head)
    payload = _read_exact(stream, n)
    if payload is None:
        return None, 0
    return pickle.loads(payload), int(n) + _HEAD.size


def _resolve(name: str) -> Callable[[Any], Any]:
    import importlib

    module, attr = JOB_REGISTRY[name]
    return getattr(importlib.import_module(module), attr)


def sidecar_main(stdin=None, stdout=None) -> int:  # pragma: no cover - runs in the child
    """The sidecar body: handshake, then FIFO over stdin frames until EOF/stop."""
    inp = stdin or sys.stdin.buffer
    out = stdout or sys.stdout.buffer
    # Anything the job prints must not corrupt the frame stream.
    sys.stdout = sys.stderr
    cpus = os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_CPUS", "")
    if cpus and hasattr(os, "sched_setaffinity"):
        try:
            cpu_set: set[int] = set()
            for part in str(cpus).split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    cpu_set.update(range(int(lo), int(hi) + 1))
                else:
                    cpu_set.add(int(part))
            if cpu_set:
                os.sched_setaffinity(0, cpu_set)
        except Exception:  # noqa: BLE001 - affinity is best effort
            pass
    import torch

    cuda_initialized = bool(torch.cuda.is_initialized())
    _write_frame(out, {"kind": "hello", "pid": os.getpid(), "cuda_initialized": cuda_initialized,
                       "trainer_imported": any(m.endswith("experiment_local_parallax_c_sweep") for m in sys.modules)})
    try:
        from mesh.runtime.qual_context import qual_knob as _qual_knob
        armed = _qual_knob("MESH_QUAL_FOLD_TAIL_FAULT_ONCE") == "1"
    except BaseException:  # noqa: BLE001 - a refused knob (SystemExit) disarms the fault, never kills the child
        armed = False
    fault = {"armed": armed, "fired": False}
    while True:
        frame = _read_frame(inp)
        if frame is None or frame.get("kind") == "stop":
            return 0
        sequence, name, inputs = frame["sequence"], frame["name"], frame["inputs"]
        t0 = time.perf_counter()
        try:
            torch.set_num_threads(max(1, int(frame.get("threads") or 1)))
            if os.environ.get("MESH_FOLD_SIDECAR_TEST_CRASH") == "1":
                os._exit(3)
            sleep_s = float(os.environ.get("MESH_FOLD_SIDECAR_TEST_SLEEP_S", "0") or 0)
            if sleep_s > 0:
                time.sleep(sleep_s)
            if fault["armed"] and not fault["fired"]:
                fault["fired"] = True
                raise RuntimeError("MESH_QUAL_FOLD_TAIL_FAULT_ONCE: injected fold-tail fault in the sidecar")
            result = _resolve(name)(inputs)
            _write_frame(out, {"kind": "result", "sequence": sequence, "result": result, "error": None,
                               "ms": (time.perf_counter() - t0) * 1000.0})
        except BaseException as error:  # noqa: BLE001 - reported to the parent, never raised here
            _write_frame(out, {"kind": "result", "sequence": sequence, "result": None,
                               "error": f"{type(error).__name__}: {str(error)[:200]}",
                               "ms": (time.perf_counter() - t0) * 1000.0})


class FoldSidecarPipeline(FoldPipeline):
    """``FoldPipeline`` whose registered jobs run in an explicit child process."""

    def __init__(self, *, max_age_steps: int, gate=None, log=print, name: str = "relora-fold-sidecar",
                 start_timeout_s: float = 120.0, job_timeout_s: float | None = None,
                 executable: str | None = None) -> None:
        self._proc: subprocess.Popen | None = None
        self._pipe_lock = threading.Lock()
        self._closed_child = False
        self._job_timeout_s = float(job_timeout_s if job_timeout_s is not None
                                    else (os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_JOB_TIMEOUT_S") or 600.0))
        self._executable = executable or sys.executable
        self._sidecar_stats = {"fold_sidecar_jobs": 0.0, "fold_sidecar_ms": 0.0, "fold_sidecar_deaths": 0.0,
                               "fold_sidecar_timeouts": 0.0, "fold_sidecar_closure_jobs": 0.0,
                               "fold_sidecar_bytes_out": 0.0, "fold_sidecar_bytes_in": 0.0, "fold_sidecar_alive": 0.0}
        self._hello: dict = {}
        self._max_pending = int(os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_MAX_PENDING", "64") or 64)
        self._max_pending_bytes = int(float(os.environ.get("MESH_FEDERATED_RELORA_FOLD_SIDECAR_MAX_PENDING_BYTES", "2e9") or 2e9))
        self._pending_bytes = 0
        self._name = name
        self._lock = threading.Lock()   # (re)created by the base __init__; needed by _start_process's stats
        self._start_process(float(start_timeout_s))
        stats = dict(self._sidecar_stats)
        super().__init__(max_age_steps=max_age_steps, gate=gate, log=log, name=name)
        self._sidecar_stats = stats

    # ---------------------------------------------------------------- process
    def _start_process(self, start_timeout_s: float) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""          # the child can never hold a CUDA context
        env.pop("LOCAL_RANK", None)
        env.pop("RANK", None)
        env["PYTHONUNBUFFERED"] = "1"
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._proc = subprocess.Popen([self._executable, "-m", "mesh.model.federated_relora_fold_sidecar"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, env=env,
                                      close_fds=True, cwd=repo)
        hello = self._await_frame(start_timeout_s)
        if hello is None or hello.get("kind") != "hello":
            self._kill_child()
            raise RuntimeError("fold sidecar did not complete its startup handshake")
        if hello.get("cuda_initialized"):
            self._kill_child()
            raise RuntimeError("fold sidecar initialized CUDA at startup (refused)")
        if hello.get("trainer_imported"):
            self._kill_child()
            raise RuntimeError("fold sidecar imported the trainer script (refused)")
        self._hello = dict(hello)
        self._sidecar_stats["fold_sidecar_alive"] = 1.0

    def _await_frame(self, timeout_s: float):
        """Read one frame from the child with a deadline (reader thread + join)."""
        box: dict = {}

        def _reader() -> None:
            try:
                box["frame"] = _read_frame(self._proc.stdout)
            except Exception as error:  # noqa: BLE001
                from mesh.runtime.async_expert_state import detach_exception_frames

                detach_exception_frames(error)
                box["error"] = error

        t = threading.Thread(target=_reader, name=self._name + "-reader", daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            return None
        if "error" in box:
            raise box["error"]
        return box.get("frame")

    def _kill_child(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)
        except Exception:  # noqa: BLE001
            pass
        self._closed_child = True          # set BEFORE closing: no lock (a blocked writer may hold it)
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def sidecar_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._closed_child

    @property
    def sidecar_pid(self) -> int | None:
        return None if self._proc is None else int(self._proc.pid)

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        with self._lock:
            out.update(self._sidecar_stats)
        out["fold_sidecar_alive"] = 1.0 if self.sidecar_alive else 0.0
        return out

    # ----------------------------------------------------------------- submit
    def submit(self, key: Any, base_version: int, compute: Callable[[], Any] | None, *, step: int,
               job: tuple[str, Any] | None = None) -> FoldTicket:
        if job is not None and job[0] not in JOB_REGISTRY:
            raise ValueError(f"{self._name}: unknown sidecar job {job[0]!r}")
        if job is None and compute is None:
            raise ValueError(f"{self._name}: submit needs a job or a compute closure")
        job_bytes = 0
        if job is not None:
            try:
                # A job declares its own admission charge (r37 A3: fold_admit carries no
                # tensors at all); otherwise it is the snapshot tensors it ships.
                job_bytes = int(getattr(job[1], "admission_bytes", 0) or 0)
                if not job_bytes:
                    for t in getattr(job[1], "masters", ()) or ():
                        job_bytes += int(t.numel()) * int(t.element_size())
            except Exception:  # noqa: BLE001
                job_bytes = 0
        with self._lock:
            if self._closed:
                raise FoldPipelineClosed(f"{self._name}: submit after close")
            if self._failed is not None:
                raise FoldPipelineFailed(f"{self._name}: poisoned: {self._failed}")
            if key in self._pending_keys:
                raise ValueError(f"{self._name}: a fold tail for {key!r} is already pending")
            if len(self._inflight) >= self._max_pending or self._pending_bytes + job_bytes > self._max_pending_bytes:
                # bounded admission: the caller folds this key synchronously (WP1 contract: a refused submit is loud)
                self._sidecar_stats["fold_sidecar_refused"] = self._sidecar_stats.get("fold_sidecar_refused", 0.0) + 1.0
                raise ValueError(f"{self._name}: admission budget exhausted (pending {len(self._inflight)}, bytes {self._pending_bytes})")
            self._pending_bytes += job_bytes
            self._sequence += 1
            ticket = FoldTicket(key=key, base_version=int(base_version), submitted_step=int(step), sequence=self._sequence)
            ticket._compute = compute  # type: ignore[attr-defined]
            ticket._job = job  # type: ignore[attr-defined]   (attached BEFORE the FIFO sees the ticket)
            ticket._job_bytes = int(job_bytes)  # type: ignore[attr-defined]
            try:
                import torch
                ticket._threads = int(torch.get_num_threads())  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                ticket._threads = 1  # type: ignore[attr-defined]
            self._queue.append(ticket)
            self._inflight.append(ticket)
            self._pending_keys[key] = ticket
            self._stats["fold_pipeline_submitted"] += 1.0
            self._stats["fold_pipeline_depth_max"] = max(self._stats["fold_pipeline_depth_max"], float(len(self._inflight)))
            self._cv.notify_all()
            return ticket

    def forget(self, key: Any) -> bool:
        """WP1 forget with an exact budget refund for a ticket that was still QUEUED: inspection,
        removal and refund happen under ONE lock acquisition (a ticket the dispatcher already
        finished is refunded by the dispatcher, never twice)."""
        with self._lock:
            ticket = self._pending_keys.pop(key, None)
            if ticket is None:
                return False
            queued = False
            try:
                self._queue.remove(ticket)
                queued = True
            except ValueError:
                pass
            try:
                self._inflight.remove(ticket)
            except ValueError:
                pass
            self._stats["fold_pipeline_forgotten"] = self._stats.get("fold_pipeline_forgotten", 0.0) + 1.0
            if queued:
                self._pending_bytes = max(0, self._pending_bytes - int(getattr(ticket, "_job_bytes", 0)))
                ticket._job_bytes = 0  # type: ignore[attr-defined]
            return True

    # ------------------------------------------------------------- dispatcher
    def _run(self) -> None:  # the dispatcher thread (replaces WP1's worker loop)
        while True:
            with self._cv:
                while not self._queue and not self._closed:
                    self._cv.wait()
                if self._closed and not self._queue:
                    return
                ticket = self._queue.popleft()
            if self._failed is not None:
                ticket.error = FoldPipelineFailed(self._failed)
                ticket.finished_at = time.perf_counter()
                ticket.done.set()
                continue
            job = getattr(ticket, "_job", None)
            t0 = time.perf_counter()
            try:
                if job is None:
                    with self._lock:
                        self._sidecar_stats["fold_sidecar_closure_jobs"] += 1.0
                    gate = self._gate() if self._gate is not None else None
                    if gate is not None:
                        with gate:
                            ticket.result = ticket._compute()  # type: ignore[attr-defined]
                    else:
                        ticket.result = ticket._compute()  # type: ignore[attr-defined]
                else:
                    ticket.result = self._run_in_sidecar(ticket, job)
            except BaseException as error:  # noqa: BLE001 - reported, never raised on the dispatcher
                # b129 OOM RCA: only type/text are read from ticket.error
                from mesh.runtime.async_expert_state import scrub_exception

                scrub_exception(error)
                ticket.error = error
                with self._lock:
                    if self._failed is None:
                        self._failed = f"{type(error).__name__}: {str(error)[:200]}"
                try:
                    self._log(f"[{self._name}] fold tail for {ticket.key!r} FAILED: {error!r}; pipeline poisoned, folds fall back to the synchronous path")
                except Exception:  # noqa: BLE001
                    pass
            finally:
                ticket.worker_ms = (time.perf_counter() - t0) * 1000.0
                ticket.finished_at = time.perf_counter()
                with self._lock:
                    self._stats["fold_pipeline_worker_ms"] += ticket.worker_ms
                    self._pending_bytes = max(0, self._pending_bytes - int(getattr(ticket, "_job_bytes", 0)))
                    ticket._compute = None  # type: ignore[attr-defined]
                    ticket._job = None  # type: ignore[attr-defined]
                ticket.done.set()

    def _run_in_sidecar(self, ticket: FoldTicket, job: tuple[str, Any]) -> Any:
        if not self.sidecar_alive:
            with self._lock:
                self._sidecar_stats["fold_sidecar_deaths"] += 1.0
            raise RuntimeError("fold sidecar process is not alive")
        name, inputs = job
        if self._closed_child:
            raise RuntimeError("fold sidecar pipes are closed")
        deadline = time.perf_counter() + self._job_timeout_s
        box: dict = {}

        def _exchange() -> None:   # serialize + write + read, all under ONE deadline, off the dispatcher
            try:
                data = _frame_bytes({"kind": "job", "sequence": int(ticket.sequence), "name": name,
                                     "inputs": inputs, "threads": int(getattr(ticket, "_threads", 1))})   # no lock held
                with self._pipe_lock:   # job and stop frames never interleave their bytes; the lock only covers the write
                    box["sent"] = _write_bytes(self._proc.stdin, data)
                box["frame"], box["received"] = _read_frame_sized(self._proc.stdout)
            except BaseException as error:  # noqa: BLE001
                # text only: the exception would cycle through this closure
                # (box) and pin the job's inputs
                box["error"] = f"{type(error).__name__}({str(error)[:200]!r})"

        worker = threading.Thread(target=_exchange, name=self._name + "-exchange", daemon=True)
        worker.start()
        worker.join(max(0.0, deadline - time.perf_counter()))
        if worker.is_alive():
            # the child stopped reading or answering: kill it (this unblocks the writer/reader), reap, poison
            with self._lock:
                self._sidecar_stats["fold_sidecar_timeouts"] += 1.0
            self._kill_child()
            worker.join(5.0)
            if worker.is_alive():   # a serializer/deserializer stuck in the parent: counted, never waited on forever
                with self._lock:
                    self._sidecar_stats["fold_sidecar_thread_leaks"] = self._sidecar_stats.get("fold_sidecar_thread_leaks", 0.0) + 1.0
            raise RuntimeError(f"fold sidecar job {name!r} for {ticket.key!r} exceeded {self._job_timeout_s:.0f} s; child killed")
        if "error" in box:
            with self._lock:
                self._sidecar_stats["fold_sidecar_deaths"] += 1.0
            raise RuntimeError(f"fold sidecar pipe broke ({box['error']}; exit code {self._proc.poll()}) during {ticket.key!r}")
        with self._lock:
            self._sidecar_stats["fold_sidecar_bytes_out"] += float(box.get("sent") or 0)
        frame = box.get("frame")
        if frame is None:
            with self._lock:
                self._sidecar_stats["fold_sidecar_deaths"] += 1.0
            raise RuntimeError(f"fold sidecar process died (exit code {self._proc.poll()}) during {ticket.key!r}")
        with self._lock:
            self._sidecar_stats["fold_sidecar_bytes_in"] += float(box.get("received") or 0)
        if frame.get("kind") != "result" or int(frame.get("sequence", -1)) != int(ticket.sequence):
            self._kill_child()
            raise RuntimeError(f"fold sidecar protocol error: {frame.get('kind')!r} seq {frame.get('sequence')!r}, expected result {ticket.sequence}")
        with self._lock:
            self._sidecar_stats["fold_sidecar_jobs"] += 1.0
            self._sidecar_stats["fold_sidecar_ms"] += float(frame.get("ms") or 0.0)
        if frame.get("error") is not None:
            raise RuntimeError(f"sidecar job {name!r} failed: {frame['error']}")
        return frame["result"]

    # ------------------------------------------------------------------ close
    def close(self, timeout_s: float = 5.0) -> None:
        """Reject new submissions, let accepted jobs drain within the deadline, then stop the child
        (serialized with the job writer), kill/reap on expiry, join the dispatcher. Idempotent."""
        with self._cv:
            self._closed = True          # submit() now raises FoldPipelineClosed
            self._cv.notify_all()
        deadline = time.perf_counter() + float(timeout_s)
        self.drain(max(0.0, deadline - time.perf_counter()))   # accepted jobs finish on the live child
        proc = self._proc
        if proc is not None and not self._closed_child:
            def _stop() -> None:
                try:
                    with self._pipe_lock:
                        _write_frame(proc.stdin, {"kind": "stop"})
                except Exception:  # noqa: BLE001 - already gone / blocked writer holds the lock
                    pass
            t = threading.Thread(target=_stop, name=self._name + "-stop", daemon=True)
            t.start()
            t.join(min(1.0, max(0.0, deadline - time.perf_counter())))
            try:
                proc.wait(timeout=min(2.0, max(0.1, deadline - time.perf_counter())))
            except Exception:  # noqa: BLE001
                pass
            self._kill_child()   # idempotent: kill (if still alive), wait, close pipes (unblocks any writer/reader)
            t.join(2.0)
            if t.is_alive():
                with self._lock:
                    self._sidecar_stats["fold_sidecar_thread_leaks"] = self._sidecar_stats.get("fold_sidecar_thread_leaks", 0.0) + 1.0
        self._worker.join(timeout=max(1.0, timeout_s))
        if self._worker.is_alive():
            with self._lock:
                self._sidecar_stats["fold_sidecar_thread_leaks"] = self._sidecar_stats.get("fold_sidecar_thread_leaks", 0.0) + 1.0


if __name__ == "__main__":  # pragma: no cover - the child entry point
    sys.exit(sidecar_main())
