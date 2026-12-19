"""C-RC2-30 local listener notices, separate from signed control authority."""

import json
import logging
import os
import queue
import threading
import time

log = logging.getLogger(__name__)
LISTENER_DRAIN_SECONDS = 10.0


def _graceful_drain_seconds() -> float:
    raw = os.environ.get('MESH_RELAY_GRACEFUL_DRAIN_S', '').strip()
    if raw:
        try:
            return max(0.5, float(raw))
        except ValueError:
            pass
    return LISTENER_DRAIN_SECONDS


def shutdown_server(server, servicer):
    """C-RC2-30: resign leaderships and drain in-flight RPCs, announce down,
    close/drain the listener, then stop dependencies."""
    servicer._listener_ready = False
    runtime = getattr(getattr(getattr(servicer, 'dyn_dispatcher', None), 'context', None),
                      'relay_runtime', None)
    started = time.monotonic()
    drain_budget = _graceful_drain_seconds()
    if runtime is not None:
        resign_fn = getattr(runtime, 'resign_and_drain', None)
        if callable(resign_fn):
            try:
                resign_fn(timeout_s=drain_budget)
            except Exception:
                log.exception('graceful relay resign_and_drain failed; continuing shutdown')
        runtime.announce_down()
    remaining_grace = max(0.5, drain_budget - (time.monotonic() - started))
    server.stop(grace=remaining_grace).wait()
    servicer.shutdown()


class ListenerState:
    """Best-effort starting/back/down notices; down is terminal per generation.

    A crash can leave any phase on disk. Consumers must verify a live pid and
    process_generation; this file has no control or readiness authority.
    """

    def __init__(self, state_dir, generation):
        self.path = state_dir / 'listener.json'
        self.generation = generation
        self.lock = threading.Lock()
        self.phase = 'starting'
        self.self_probe_unix_ns = None
        self._pending = queue.SimpleQueue()
        self._warning_lock = threading.Lock()
        self._warned = False
        self._writer = threading.Thread(target=self._write_notices, daemon=True,
                                        name='dyn-listener-notice')
        self._writer.start()

    def _warn_once(self, reason):
        with self._warning_lock:
            if self._warned:
                return
            self._warned = True
        log.warning('best-effort listener notice unavailable: %s', reason)

    def _write_notices(self):
        # Only this daemon touches the filesystem, preserving publication order
        # even when an earlier write stalls. Never join it on stop/drain.
        while True:
            phase, document, completed = self._pending.get()
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temp = self.path.with_suffix('.tmp')
                temp.write_text(document)
                temp.replace(self.path)
            except OSError as exc:
                self._warn_once(exc)
            finally:
                completed.set()
            if phase == 'down':
                return

    def _publish(self, phase):
        # [DECISION] The local lifecycle descriptor is an operator/discovery
        # notice, never RelayHealth or control authority. Allow at most 100ms
        # for atomic publication before proceeding, including on stop/drain;
        # filesystem I/O/fsync can never hold the caller. Failed/stalled writes
        # do not prevent the in-memory transition or actual listener teardown.
        self.phase = phase
        document = json.dumps(dict(
            phase=phase, pid=os.getpid(), process_generation=self.generation,
            self_probe_unix_ns=self.self_probe_unix_ns,
            published_unix_ns=time.time_ns(),
        )) + '\n'
        completed = threading.Event()
        self._pending.put((phase, document, completed))
        if not completed.wait(.1):
            self._warn_once('publication exceeded 100ms')

    def starting(self):
        with self.lock:
            if self.phase == 'down':
                raise RuntimeError('down is terminal for this listener generation')
            self.self_probe_unix_ns = None
            self._publish('starting')

    def back(self, self_probe_unix_ns):
        with self.lock:
            if self.phase != 'starting' or self_probe_unix_ns <= 0:
                raise RuntimeError('listener readiness requires a successful startup probe')
            self.self_probe_unix_ns = self_probe_unix_ns
            self._publish('back')

    def down(self):
        with self.lock:
            if self.phase != 'down':
                self._publish('down')
