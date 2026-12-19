"""Optional local wall/CPU-time diagnostics; no payloads, keys or protocol effects.

MESH_DYN_TRACE=1 records per-process JSONL under the relay state directory.
Each request retains participant/auth sequence and nested stage correlation.
"""

from contextlib import contextmanager
from functools import wraps
import atexit
import json
import logging
import os
import threading
import time


class Trace:
    def __init__(self, directory):
        self.local = threading.local()
        self.lock = threading.Lock()
        self.fd = None
        self.pending = []
        self.dropped = 0
        self.stop = threading.Event()
        self.writer = None
        if os.environ.get('MESH_DYN_TRACE') == '1':
            directory.mkdir(parents=True, exist_ok=True)
            self.fd = os.open(directory / 'rpc-stages.jsonl', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            self.writer = threading.Thread(target=self._write_loop, name='dyn-rpc-trace', daemon=True)
            self.writer.start()
            atexit.register(self.close)

    @contextmanager
    def stage(self, name, **fields):
        if self.fd is None:
            yield fields
            return
        previous = getattr(self.local, 'fields', {})
        current = {**previous, **fields, 'stage': name}
        self.local.fields = current
        start = time.monotonic()
        cpu_start = time.thread_time()
        try:
            yield current
        except BaseException as exc:
            current.update(status=int(exc.status) if hasattr(exc, 'status') else type(exc).__name__, detail=str(exc))
            raise
        finally:
            self.local.fields = previous
            row = {**current, 'start': start, 'elapsed_s': time.monotonic() - start,
                   'cpu_s': time.thread_time() - cpu_start,
                   'unix': time.time(), 'pid': os.getpid(), 'thread': threading.current_thread().name}
            raw = (json.dumps(row, separators=(',', ':')) + '\n').encode()
            with self.lock:
                if self.fd is not None:
                    if len(self.pending) < 8192:
                        self.pending.append(raw)
                    else:
                        self.dropped += 1

    def _flush(self):
        with self.lock:
            rows, self.pending = self.pending, []
            fd = self.fd
            if self.dropped:
                rows.append((json.dumps(dict(stage="trace.dropped", count=self.dropped)) + "\n").encode())
                self.dropped = 0
        if fd is None or not rows:
            return
        try:
            raw = b"".join(rows)
            while raw:
                written = os.write(fd, raw)
                raw = raw[written:]
        except OSError:
            logging.getLogger(__name__).exception("local RPC trace disabled after write failure")
            with self.lock:
                if self.fd is not None:
                    os.close(self.fd)
                    self.fd = None

    def _write_loop(self):
        while not self.stop.wait(.05):
            self._flush()
        self._flush()

    def close(self):
        self.stop.set()
        if self.writer is not None:
            self.writer.join()
            self.writer = None
        with self.lock:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None


def traced(name):
    def decorate(fn):
        @wraps(fn)
        def call(self, *args, **kwargs):
            try:
                return invoke(self, *args, **kwargs)
            except Exception as exc:
                counters = getattr(self, 'traffic', None)
                if counters is None:
                    counters = getattr(getattr(self, 'runtime', None), 'traffic', None)
                if counters is not None and hasattr(exc, 'status'):
                    fields = {}
                    if args and hasattr(args[0], 'participant_id'):
                        fields.update(participant=args[0].participant_id, sequence=args[0].sequence)
                    counters.refusal(name, exc.status, getattr(exc, 'detail', str(exc)), **fields)
                raise

        def invoke(self, *args, **kwargs):
            trace = getattr(self, 'trace', None)
            if trace is None or trace.fd is None:
                return fn(self, *args, **kwargs)
            fields = {}
            if args and hasattr(args[0], 'participant_id'):
                ctx = args[0]
                fields.update(method=name, participant=ctx.participant_id, sequence=ctx.sequence,
                              deadline=ctx.deadline, remaining_s=ctx.deadline - time.monotonic())
            elif name == "authenticate" and args:
                try:
                    from mesh.wire import envelope
                    auth = envelope.open_envelope(args[0])["_body"]
                    fields.update(method=kwargs.get("method"), participant=auth["participant_id"],
                                  sequence=auth["sequence"])
                except Exception:
                    pass  # Diagnostic decoding never changes authentication.
            with trace.stage(name, **fields) as row:
                result = fn(self, *args, **kwargs)
                if hasattr(result, 'status'):
                    row['status'] = int(result.status)
                    if getattr(result, 'detail', ''):
                        row['detail'] = result.detail
                return result
        return call
    return decorate


class TracedLock:
    """Measure only lock acquisition; retain its exact blocking arguments."""

    def __init__(self, lock, trace, name):
        self.lock, self.trace, self.name = lock, trace, name

    def acquire(self, *args, **kwargs):
        with self.trace.stage(self.name):
            return self.lock.acquire(*args, **kwargs)

    def release(self):
        return self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()
