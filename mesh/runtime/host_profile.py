"""Bounded, opt-in host tax profiling. No torch/proc work while disabled."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

_ACTIVE = None


class ProfilerOwner:
    """One torch profiler at a time on the trainer thread.

    Callers retain requests when start returns None and retry at a step boundary.
    """
    def __init__(self):
        self.profiler = None
        self.owner = None

    @property
    def active(self):
        return self.owner is not None

    def start(self, owner, factory):
        if self.active:
            return None
        profiler = factory()
        profiler.__enter__()
        self.profiler, self.owner = profiler, owner
        return profiler

    def stop(self, owner):
        if self.owner != owner:
            raise RuntimeError("profiler stopped by a different owner")
        try:
            self.profiler.__exit__(None, None, None)
        finally:
            self.profiler = self.owner = None


def _clock():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return time.perf_counter(), usage.ru_utime, usage.ru_stime


def thread_cpu(root=Path("/proc/self/task")):
    """Snapshot Linux TID/starttime keys, robust to spaces/parentheses in comm."""
    result = {}
    try:
        paths = list(root.iterdir())
    except OSError:
        return result
    ticks = os.sysconf("SC_CLK_TCK")
    for path in paths:
        try:
            raw = (path / "stat").read_text()
            fields = raw[raw.rfind(")") + 2:].split()
            result[(int(path.name), fields[19])] = (
                (path / "comm").read_text().strip(), int(fields[11]) / ticks, int(fields[12]) / ticks)
        except (OSError, ValueError, IndexError):
            continue
    return result


@contextmanager
def lane_profile():
    """Include worker lane cost; process CPU overlaps the main-thread phases."""
    active = _ACTIVE
    if active is None:
        yield
        return
    with active.measure("lane-polls-worker"):
        yield


class HostProfile:
    def __init__(self, output_dir, *, log=print, profiler_factory=None, owner=None):
        self.output_dir = Path(output_dir)
        self.log = log
        self.factory = profiler_factory
        self.owner = owner if owner is not None else ProfilerOwner()
        self.profiler = None
        self.remaining = 0
        self.last_request = None
        self.rows = []
        self.current = None
        self.phase = None
        self.phase_scope = None
        self.lock = threading.Lock()

    def request(self, entry, sequence, step):
        # Unrelated merged control pushes must not re-arm an unchanged entry.
        if entry is None:
            self.finish()
            self.last_request = None
            return
        request_key = entry.steps  # expiry rebasing during a merge is not a new request
        if request_key == self.last_request or self.owner.active:
            return
        self.last_request = request_key
        try:
            import torch
            self.output_dir.mkdir(parents=True, exist_ok=True)
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            factory = self.factory or torch.profiler.profile
            self.profiler = self.owner.start(
                "host", lambda: factory(activities=activities, with_stack=False, acc_events=True))
            self.remaining = entry.steps
            self.rows = []
            self.before_threads = thread_cpu()
            self.last_threads = dict(self.before_threads)
            self.sequence = sequence
            self.start_step = step
            self.stem = f"host_profile_s{sequence}_step{step}_{time.time_ns()}"
            self.previous_hook = sys.getprofile()
            sys.setprofile(self._calls)
            global _ACTIVE
            _ACTIVE = self
        except Exception as exc:
            if self.owner.owner == "host":
                self.owner.stop("host")
            self.profiler = None
            self.log(f"host_profile_error={exc}")

    def note_thread_exit(self):
        with self.lock:
            self.last_threads.update(thread_cpu())

    @staticmethod
    def _record_call(row, phase, frame, event, arg):
        name = getattr(arg, "__name__", "") if event == "c_call" else ""
        if name in ("item", "cpu", "tolist") and type(getattr(arg, "__self__", None)).__module__ == "torch":
            pass
        elif event == "call" and frame.f_code.co_name == "synchronize" and frame.f_globals.get("__name__", "").startswith("torch.cuda"):
            name = "synchronize"
        else:
            return
        row["host_calls"][name] += 1
        row["host_calls_by_phase"].setdefault(phase or "unassigned", Counter())[name] += 1

    def _calls(self, frame, event, arg):
        # API calls can be CPU no-ops. CUDA runtime waits live in the trace.
        if self.current is not None:
            self._record_call(self.current, self.phase, frame, event, arg)
        if self.previous_hook is not None:
            self.previous_hook(frame, event, arg)

    def begin_step(self, step, lane_metrics=None):
        if self.profiler is None:
            return
        if self.current is not None:
            self.set_phase(None)
            self.current["incomplete"] = True
        self.current = {"step": int(step), "phases": {}, "host_calls": Counter(item=0, cpu=0, tolist=0, synchronize=0), "host_calls_by_phase": {}}
        self.lane_before = {k: v for k, v in (lane_metrics or {}).items() if "pollgpu_" in k}
        self.rows.append(self.current)
        self.set_phase("bookkeeping")

    def _add(self, row, name, before):
        delta = dict(zip(("wall_s", "user_s", "system_s"), (b-a for a,b in zip(before, _clock()))))
        with self.lock:
            phase = row["phases"].setdefault(name, dict.fromkeys(delta, 0.0))
            for key, value in delta.items():
                phase[key] += value

    @contextmanager
    def measure(self, name):
        row = self.current
        if row is None:
            yield
            return
        before = _clock()
        previous = sys.getprofile()
        def count(frame, event, arg):
            self._record_call(row, name, frame, event, arg)
            if previous is not None and previous != self._calls:
                previous(frame, event, arg)
        sys.setprofile(count)
        try:
            yield
        finally:
            sys.setprofile(previous)
            self._add(row, name, before)

    def set_phase(self, name):
        if self.profiler is None or self.current is None:
            return
        if self.phase is not None:
            self._add(self.current, self.phase, self.phase_start)
            self.phase_scope.__exit__(None, None, None)
        self.phase = name
        self.phase_scope = None
        if name is not None:
            import torch
            self.phase_start = _clock()
            self.phase_scope = torch.profiler.record_function(f"host_step/{self.current['step']}/{name}")
            self.phase_scope.__enter__()

    def end_step(self, lane_metrics=None):
        if self.profiler is None or self.current is None:
            return
        self.set_phase(None)
        self.current["pollgpu"] = {k: v - self.lane_before.get(k, 0) for k, v in (lane_metrics or {}).items() if "pollgpu_" in k}
        self.current = None
        with self.lock:
            self.last_threads.update(thread_cpu())
        self.profiler.step()
        self.remaining -= 1
        if self.remaining == 0:
            self.finish()

    def finish(self):
        if self.profiler is None:
            return
        global _ACTIVE
        _ACTIVE = None
        self.set_phase(None)
        if self.current is not None:
            self.current["incomplete"] = True
            self.current = None
        sys.setprofile(self.previous_hook)
        profiler, self.profiler = self.profiler, None
        try:
            with self.lock:
                self.last_threads.update(thread_cpu())
            self.owner.stop("host")
            trace = self.output_dir / (self.stem + ".trace.json")
            profiler.export_chrome_trace(str(trace))
            threads = {}
            for key, (name, user, system) in self.last_threads.items():
                before = self.before_threads.get(key, (name, 0, 0))
                counts = threads.setdefault(name, {"user_s": 0.0, "system_s": 0.0})
                counts["user_s"] += max(0, user-before[1])
                counts["system_s"] += max(0, system-before[2])
            payload = {"sequence": self.sequence, "start_step": self.start_step,
                       "steps": self.rows, "threads": threads, "trace": str(trace),
                       "partial": self.remaining > 0,
                       "notes": "Phase CPU is process-wide; worker phases overlap. Wall is host time without added CUDA fences. Thread snapshots omit threads born and exited between samples; exited threads are lower bounds. host_calls counts trainer and profiled lane API calls, not necessarily GPU stalls."}
            line = json.dumps(payload, sort_keys=True)
            (self.output_dir / (self.stem + ".json")).write_text(line + "\n")
            self.log("host_profile=" + line)
        except Exception as exc:
            self.log(f"host_profile_error={exc}")
