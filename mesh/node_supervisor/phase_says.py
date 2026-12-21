"""The supervisor says what it is doing, from process start (operations lane).

A learner was seen alive and silent for good between admission and the rank launch, with nothing in
any log.  One daemon thread watches the supervisor's phase and writes

* one plain line at every change of phase (``LEARNER: [boot] contacting the fleet ...``),
* at least one line per ``HEARTBEAT_S`` while a phase lasts, saying what is waited for and for how
  long,
* once per phase, when the phase has lasted longer than its bound: a counted ``OPS_SAID role=learner
  kind=stalled place=start reason=phase_<phase>`` line, the plain line, and the stacks of every
  thread of the supervisor into ``logs/supervisor_stalled_stacks.log`` (the evidence the silent
  hang never left).

In the ``running`` phase the lines continue until the rank has made its first step (its progress
file), with the age of the rank log's last growth; after the first step the rank's own lines speak.

The thread reads; it never stops, signals or changes anything.
"""
from __future__ import annotations

import faulthandler
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from mesh.node_supervisor import volunteer_says as says
from mesh.runtime.said import Said

POLL_S = 0.5
HEARTBEAT_S = 60.0
# Normal upper bound of a phase, seconds; a phase not named waits DEFAULT_STALL_AFTER_S.  The boot
# phase has its own deadline (the supervisor ends the start there); its bound here is that deadline.
STALL_AFTER_S: dict[str, float] = {
    "init": 60.0, "self_check": 120.0, "identity": 60.0, "sidecar": 120.0, "launching": 300.0,
    # hydration of a cold join: an hour and a half on a slow line is still normal
    "running": 5400.0,
}
DEFAULT_STALL_AFTER_S = 600.0
_QUIET = ("exited",)


class PhaseNarrator:
    def __init__(self, read_phase: Callable[[], str], write: Callable[[str], None], *, log_dir: Optional[Path] = None,
                 boot_deadline_s: Optional[float] = None, first_step_seen: Optional[Callable[[], bool]] = None,
                 rank_log: Optional[Path] = None, clock: Callable[[], float] = time.monotonic,
                 stop_probe: Optional[Callable[[], Optional[dict]]] = None) -> None:
        self._read_phase = read_phase
        self._write = write
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._boot_deadline_s = boot_deadline_s
        self._first_step_seen = first_step_seen
        self._rank_log = Path(rank_log) if rank_log is not None else None
        self._clock = clock
        self._stop_probe = stop_probe
        self.stop_said = False
        self._stop = threading.Event()
        self._step_lock = threading.RLock()
        self.said = Said("learner", emit=self._safe_write, clock=clock)
        self._thread = threading.Thread(target=self._run, name="parallax-phase-says", daemon=True)
        self.phase: Optional[str] = None
        self.lines = 0

    def _safe_write(self, text: str) -> None:
        try:
            self.lines += 1
            self._write(text)
        except Exception:  # noqa: BLE001
            pass

    def start(self) -> "PhaseNarrator":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self._step(final=True)

    def _bound(self, phase: str) -> float:
        if phase == "boot" and "boot" not in STALL_AFTER_S and self._boot_deadline_s:
            return float(self._boot_deadline_s) + 30.0   # the supervisor ends the start at the deadline itself
        return float(STALL_AFTER_S.get(phase, DEFAULT_STALL_AFTER_S))

    def _log_idle_s(self) -> float:
        try:
            return max(0.0, time.time() - self._rank_log.stat().st_mtime) if self._rank_log is not None else 0.0
        except OSError:
            return 0.0

    def _dump_stacks(self, phase: str, waited: float) -> None:
        if self._log_dir is None:
            return
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            with (self._log_dir / "supervisor_stalled_stacks.log").open("a", encoding="utf-8") as handle:
                handle.write(f"\n=== phase={phase} waited_s={waited:.0f} at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
                handle.flush()
                faulthandler.dump_traceback(file=handle, all_threads=True)
        except Exception:  # noqa: BLE001
            pass

    _entered = 0.0
    _last_line = 0.0
    _stalled_said = False
    _done_running = False

    def _step(self, *, final: bool = False) -> None:
        with self._step_lock:
            self._step_locked(final=final)

    def _step_locked(self, *, final: bool = False) -> None:
        try:
            now = self._clock()
            for sayer in list(_SAYERS):
                sayer.tick()
            self._say_stop_request()
            phase = str(self._read_phase() or "init")
            if phase != self.phase:
                previous, took = self.phase, now - self._entered
                self.phase, self._entered, self._last_line, self._stalled_said = phase, now, now, False
                key = f"phase.{phase}" if f"phase.{phase}" in says.TEXTS else "phase.other"
                text = says.line(key, phase=phase)
                if previous is not None:
                    text += says.line("phase.took", previous=previous, took_s=took)[len(says.PREFIX) - 1:]
                self._safe_write(text)
                return
            if final or phase in _QUIET:
                return
            if phase == "running":
                if self._done_running:
                    return
                if self._first_step_seen is not None and self._first_step_seen():
                    self._done_running = True
                    return
            waited = now - self._entered
            bound = self._bound(phase)
            if not self._stalled_said and waited > bound:
                self._stalled_said = True
                self._dump_stacks(phase, waited)
                self.said.say("start", f"phase_{phase}", kind="stalled", who="supervisor",
                              detail=f"waited_s={waited:.0f} bound_s={bound:.0f}")
                self._safe_write(says.line("phase.stalled", phase=phase, waited_s=waited, normal_s=bound,
                                           log_dir=str(self._log_dir) if self._log_dir else "the logs directory"))
                self._last_line = now
                return
            if now - self._last_line >= HEARTBEAT_S:
                self._last_line = now
                what_key = f"phase.what.{phase}" if f"phase.what.{phase}" in says.TEXTS else "phase.what.other"
                what = says.line(what_key, log_idle_s=self._log_idle_s())[len(says.PREFIX):]
                self._safe_write(says.line("phase.still", phase=phase, what=what, waited_s=waited, normal_s=bound))
                if self._stalled_said:
                    self.said.say("start", f"phase_{phase}", kind="stalled", who="supervisor",
                                  detail=f"waited_s={waited:.0f} bound_s={bound:.0f}")
        except Exception:  # noqa: BLE001 - a narrator never harms what it describes
            pass

    def _say_stop_request(self) -> None:
        """SIGTERM / SIGINT arrived: say once what happens now (the handler itself only sets flags)."""
        if self.stop_said or self._stop_probe is None:
            return
        info = self._stop_probe()
        if not info:
            return
        self.stop_said = True
        self._safe_write(says.line(
            "stop.requested", signal=info.get("signal", "signal"), bound_s=float(info.get("bound_s", 0.0)),
            since_ckpt=("" if info.get("since_checkpoint_s") is None
                        else f" (about {says.human_time(info['since_checkpoint_s'])} of training)")))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._step()
            self._stop.wait(POLL_S)


def _since_checkpoint_s(state) -> Optional[float]:
    """Seconds since the rank last reported a written local checkpoint, if it reported one."""
    try:
        with state._lock:
            ranks = dict(state._body.get("learner_ops") or {})
        newest = None
        for body in ranks.values():
            at = ((body or {}).get("checkpointing") or {}).get("last_written_unix")
            if isinstance(at, (int, float)):
                newest = at if newest is None else max(newest, at)
        return None if newest is None else max(0.0, time.time() - float(newest))
    except Exception:  # noqa: BLE001
        return None


def say_exit(narrator, decision: dict, signaled: dict, state, config, log) -> None:
    """The supervisor's hook at its end: the plain line for how it ended.  Never raises."""
    try:
        if narrator is not None:
            narrator.stop()
        write = narrator._safe_write if narrator is not None else (log or (lambda _t: None))
        code = int(decision.get("code", 0))
        if signaled.get("hit") and code == 0:
            if narrator is not None and not narrator.stop_said:
                narrator._say_stop_request()
            took = max(0.0, time.monotonic() - float(signaled.get("at") or time.monotonic()))
            grace = float(getattr(config, "sigkill_grace_s", 5.0) or 0.0)
            # the stop routine ends by force what has not exited after the grace: a stop that took
            # that long needed it
            write(says.line("stop.forced" if grace > 0 and took >= grace else "stop.clean", took_s=took,
                            restart="start the service again, or run the same command"))
            return
        with state._lock:
            context = {k: state._body.get(k) for k in ("clock_offset_ms", "clock_source", "clock_error")}
        context["bootstrap"] = str(getattr(config, "bootstrap", "") or "")
        context["volume"] = str(getattr(config, "volume", "") or "")
        text = says.explain_exit(exit_class=str(decision.get("exit_class", "")), status_name=str(decision.get("status_name", "")),
                                 code=code, reason=str(decision.get("reason", "") or ""), context=context,
                                 log_dir=str(Path(config.volume) / "logs"))
        if text:
            write(text)
    except Exception:  # noqa: BLE001
        pass


def start_for_supervisor(state, get_log: Callable[[], Optional[Callable[[str], None]]], config,
                         signaled: Optional[dict] = None) -> Optional[PhaseNarrator]:
    """The supervisor's one hook: start the narrator over its status body.  Never raises."""
    try:
        import sys

        volume = Path(config.volume)

        def read_phase() -> str:
            with state._lock:
                return str(state._body.get("phase") or "init")

        def write(text: str) -> None:
            log = get_log()
            if log is not None:
                log(text)                      # the supervisor's log writes to its file and to stderr
            else:
                print(text, file=sys.stderr, flush=True)

        def first_step_seen() -> bool:
            try:
                for path in (volume / "ranks").glob("rank*.progress"):
                    text = path.read_text(encoding="utf-8").strip()
                    if text and int(text, 10) > 0:
                        return True
            except Exception:  # noqa: BLE001
                return False
            return False

        def stop_probe() -> Optional[dict]:
            if not signaled or not signaled.get("hit"):
                return None
            import signal as _signal

            try:
                name = _signal.Signals(int(signaled.get("signum", 0))).name
            except Exception:  # noqa: BLE001
                name = "signal"
            return {"signal": name, "bound_s": float(getattr(config, "sigkill_grace_s", 5.0) or 0.0) + 5.0,
                    "since_checkpoint_s": _since_checkpoint_s(state)}

        narrator = PhaseNarrator(read_phase, write, log_dir=volume / "logs", stop_probe=stop_probe,
                                 boot_deadline_s=float(getattr(config, "boot_deadline_s", 0) or 0) or None,
                                 first_step_seen=first_step_seen, rank_log=volume / "logs" / "rank0.log")
        # A phase can last less than one poll: the line of a change of phase is written when the
        # supervisor sets it (the status body is updated first, exactly as before).
        update = state.update

        def update_and_say(**kwargs):
            update(**kwargs)
            if "phase" in kwargs:
                narrator._step()

        state.update = update_and_say
        narrator._step()
        return narrator.start()
    except Exception:  # noqa: BLE001
        return None


def note_learner_ops(state, rank: int, body) -> None:
    """The rank printed ``LEARNER_OPS {"<section>": {...}}``: the status body keeps the last one per rank
    and section (``learner_ops``), with the wall-clock second it was printed (``_at``)."""
    if not isinstance(body, dict):
        return
    now = round(time.time(), 1)
    with state._lock:
        ranks = state._body.setdefault("learner_ops", {})
        entry = ranks.setdefault(str(int(rank)), {"_at": {}})
        for section, value in list(body.items())[:16]:
            if isinstance(section, str) and section != "_at" and isinstance(value, dict):
                entry[section] = value
                entry["_at"][section] = now


def rank_log_hooks(state, rank: int, log) -> dict:
    """The keyword arguments the supervisor adds to a rank's log reader: the status page's entries
    and the rank's plain lines into the supervisor's own log (which the person at the terminal, or the
    service's journal, shows)."""
    def says_line(text: str) -> None:
        if log is not None:
            log(text)

    sayer = HealthSayer(says_line)
    _SAYERS.append(sayer)
    del _SAYERS[:-8]
    join = JoinProgressSayer(says_line, lambda body, _rank=int(rank): note_learner_ops(state, _rank, body))
    return {"on_ops": lambda body, _rank=int(rank): note_learner_ops(state, _rank, body), "on_says": says_line,
            "on_state": sayer.note, "on_progress": join.note}


_SAYERS: list = []


class HealthSayer:
    """The rank's health lines in plain words (``volunteer_says.holding`` / ``resumed``).

    ``{"control": {"state": "relays_unreachable", "for_s", "bound_s"}}``: no relay gives a usable
    answer; training is held; the rank gives up after ``bound_s``.  ``{"control": {"state":
    "operator_pause", "since_unix"}}``: the operators' signed pause.  ``{"trunk": {"state":
    "trunk_stalled"}}``: no home publishes (all fragments).  ``{"trunk": {"state": "offers_refused"}}``:
    the homes refuse this learner's offers.  A partial stall is not said: some fragments publish, the
    learner trains on, and a small healthy fleet shows it for minutes at a time.  While a state lasts
    the line is repeated once a minute (``tick``)."""

    _TRUNK = {"trunk_stalled": "trunk_stalled", "offers_refused": "offers_refused"}

    def __init__(self, out) -> None:
        self._out = out
        self._active: dict[str, tuple] = {}      # reason -> (since_ts, until_ts, detail)
        self._lock = threading.Lock()

    def _hold(self, reason: str, since_ts: float, until_ts=None, detail: str = "") -> None:
        with self._lock:
            known = self._active.get(reason)
            since_ts = min(since_ts, known[0]) if known else since_ts
            self._active[reason] = (since_ts, until_ts, detail)
        says.holding(reason, since_ts, until_ts, detail=detail, out=self._out)

    def _clear(self, reasons) -> None:
        for reason in reasons:
            with self._lock:
                known = self._active.pop(reason, None)
            if known is not None:
                says.resumed(reason, out=self._out)

    def note(self, body) -> None:
        try:
            if not isinstance(body, dict):
                return
            now = time.time()
            control = body.get("control")
            if isinstance(control, dict):
                state = str(control.get("state") or "")
                if state == "relays_unreachable":
                    since = now - float(control.get("for_s") or 0.0)
                    bound = control.get("bound_s")
                    self._hold("unreachable", since, since + float(bound) if bound else None)
                elif state == "operator_pause":
                    since = float(control.get("since_unix") or now)
                    until = control.get("until_unix")
                    self._hold("operator_pause", since, float(until) if until else None)
                elif state == "ok":
                    self._clear(("unreachable", "operator_pause"))
            trunk = body.get("trunk")
            if isinstance(trunk, dict):
                state = str(trunk.get("state") or "")
                reason = self._TRUNK.get(state)
                if reason is not None:
                    reasons = trunk.get("refused_reasons") or []
                    detail = ""
                    if reason == "offers_refused":
                        detail = ("the operators have stopped part of the run" if "stopped" in reasons
                                  else "reason: " + ", ".join(str(r) for r in reasons[:4]) if reasons else "")
                    self._hold(reason, now - float(trunk.get("for_s") or 0.0), None, detail)
                    self._clear(r for r in self._TRUNK.values() if r != reason)
                else:
                    self._clear(self._TRUNK.values())
        except Exception:  # noqa: BLE001
            pass

    def tick(self) -> None:
        try:
            with self._lock:
                active = list(self._active.items())
            for reason, (since_ts, until_ts, detail) in active:
                says.holding(reason, since_ts, until_ts, detail=detail, out=self._out)
        except Exception:  # noqa: BLE001
            pass


JOIN_PROGRESS_EVERY_S = 15.0
_JOIN_STAGES = {"load": "downloading and loading the model", "readback": "checking the loaded model"}


class JoinProgressSayer:
    """The restore's progress events (``{"event": "checkpoint_restore_progress", "phase", "bytes_done",
    "bytes_total", "rate_mib_s", "elapsed_s"}``, printed by the rank while the first join downloads and
    loads) as plain lines: bytes of the total, percent, rate, time left; at most one per
    ``JOIN_PROGRESS_EVERY_S``; one completion line.  The rate is the recent one (last minute of
    events) when two events of a stage are at hand, else the event's own."""

    def __init__(self, out, note_ops=None, clock: Callable[[], float] = time.monotonic) -> None:
        self._out = out
        self._note_ops = note_ops
        self._clock = clock
        self._last_line: Optional[float] = None
        self._stage = ""
        self._samples: list = []
        self._done = False

    def note(self, event) -> None:
        try:
            if not isinstance(event, dict) or event.get("event") != "checkpoint_restore_progress" or self._done:
                return
            phase = str(event.get("phase") or "")
            total = int(event.get("bytes_total") or 0)
            done = int(event.get("bytes_done") or 0)
            now = self._clock()
            if phase == "complete":
                self._done = True
                self._out(says.line("join.done", done=says.human_bytes(total or done),
                                    took=says.human_time(float(event.get("elapsed_s") or 0.0))))
                self._status(True, "complete", total or done, total, 0.0, 0.0)
                return
            if phase == "preflight" or done <= 0:
                return
            stage = _JOIN_STAGES.get(phase.split(":", 1)[0], phase or "working")
            if stage != self._stage:
                self._stage, self._samples = stage, []
            self._samples.append((now, done))
            while len(self._samples) > 2 and now - self._samples[0][0] > 60.0:
                self._samples.pop(0)
            first_t, first_b = self._samples[0]
            if len(self._samples) >= 2 and now - first_t >= 5.0 and done > first_b:
                rate = (done - first_b) / (now - first_t)
            else:
                rate = float(event.get("rate_mib_s") or 0.0) * float(1 << 20)
            left = (total - done) / rate if rate > 0 and total > done else 0.0
            self._status(False, stage, done, total, rate, left)
            if self._last_line is not None and now - self._last_line < JOIN_PROGRESS_EVERY_S:
                return
            self._last_line = now
            if total > 0:
                self._out(says.line("join.progress", stage=stage, done=says.human_bytes(done),
                                    total=says.human_bytes(total), percent=100.0 * done / total,
                                    rate=says.human_bytes(rate),
                                    left=says.human_time(left) if rate > 0 else "unknown time"))
            else:
                self._out(says.line("join.progress_unknown", stage=stage, done=says.human_bytes(done),
                                    rate=says.human_bytes(rate)))
        except Exception:  # noqa: BLE001
            pass

    def _status(self, done_flag: bool, stage: str, done: int, total: int, rate: float, left: float) -> None:
        if self._note_ops is None:
            return
        self._note_ops({"join": {
            "done": bool(done_flag), "stage": stage, "bytes_done": int(done), "bytes_total": int(total),
            "percent": round(100.0 * done / total, 1) if total > 0 else None,
            "rate_bytes_s": round(rate, 1), "left_s": round(left, 1)}})
