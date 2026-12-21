"""What the learner says to the person who runs it.

Every line a volunteer is meant to read starts with ``LEARNER: `` and is built from ONE table
(:data:`TEXTS`), so the wording can be reviewed and translated in one place.  The technical line
(``RANK_FAILED``, ``trunk_OUTAGE_ALARM``, an exit code) stays in the log for operators; the plain
line stands beside it and says three things: what is happening, whether anything is wrong with
this machine, and what to do next.

Nothing here decides anything: the functions format and print, are rate-limited where a state can
last, and never raise into their caller.

Parts:

* :func:`line` / :func:`say`: one line from the table.
* :class:`Progress`: the first join's download (bytes, percent, rate, time left; at most one line
  per ``every_s``).
* :func:`holding`: while the fleet is unreachable or paused, at most one line a minute.
* :func:`explain_exit` / :func:`explain_join_failure`: a plain reason and the next step for each
  refusal a volunteer can cause or fix, mapped from the real exit class, status name, code and
  reason text of the supervisor and of the join command.
* :func:`stop_requested` / :func:`stopped`: a clean stop.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from typing import Callable, Optional

PREFIX = "LEARNER: "

# key -> text.  ``{name}`` fields are filled by the caller; a missing field prints as ``?``.
TEXTS: dict[str, str] = {
    # ---- start-up phases (phase_says) -------------------------------------------------------
    "phase.init": "[init] starting",
    "phase.self_check": "[self_check] checking this machine (free disk, clock, hardware)",
    "phase.identity": "[identity] opening this machine's own key (it never leaves this machine)",
    "phase.sidecar": "[sidecar] starting the network helper (it only dials OUT; no port is opened to the internet)",
    "phase.boot": "[boot] contacting the fleet: admission, time check, run parameters",
    "phase.launching": "[launching] accepted by the fleet; starting the training process",
    "phase.running": "[running] the training process is started; the first training step comes after the model is "
                     "downloaded and loaded (progress lines follow)",
    "phase.draining": "[draining] stopping",
    "phase.stopping": "[stopping] stopping",
    "phase.exited": "[exited] stopped",
    "phase.other": "[{phase}] working",
    "phase.took": " (the previous phase, {previous}, took {took_s:.0f} s)",
    "phase.still": "[{phase}] still {what} (waited {waited_s:.0f} s so far; this is normal for up to {normal_s:.0f} s)",
    "phase.stalled": "[{phase}] this is taking longer than expected ({waited_s:.0f} s, normally under {normal_s:.0f} s). "
                     "Nothing needs to be done yet; it keeps trying. If it stays here, send the operators the files "
                     "in {log_dir} (supervisor.log and supervisor_stalled_stacks.log)",
    "phase.what.init": "starting",
    "phase.what.self_check": "checking this machine",
    "phase.what.identity": "opening this machine's key",
    "phase.what.sidecar": "starting the network helper",
    "phase.what.boot": "waiting for the fleet to answer (admission, time check, run parameters)",
    "phase.what.launching": "starting the training process",
    "phase.what.running": "loading the model; no training step yet (the training log last grew {log_idle_s:.0f} s ago)",
    "phase.what.other": "working",
    # ---- first join -------------------------------------------------------------------------
    "join.progress": "first join, {stage}: {done} of {total} ({percent:.1f}%) at {rate}/s, about {left} left",
    "join.progress_unknown": "first join, {stage}: {done} so far at {rate}/s (total size not known yet)",
    "join.stage_done": "first join, {stage}: done, {done} in {took}",
    "join.done": "first join complete: {done} in {took}; the first training step follows",
    # ---- holding ----------------------------------------------------------------------------
    "holding.unreachable": "holding: the fleet cannot be reached since {since} ({minutes:.0f} min). Nothing is wrong "
                           "with your machine. Training is paused and resumes by itself when the fleet answers{until}.",
    "holding.trunk_stalled": "holding: the fleet has published no model update since {since} ({minutes:.0f} min). "
                             "Nothing is wrong with your machine. It resumes by itself when the fleet publishes "
                             "again{until}.",
    "holding.operator_pause": "holding: the operators paused the whole run at {since} ({minutes:.0f} min ago). Nothing "
                              "is wrong with your machine. Leave it running: it resumes by itself when they resume "
                              "the run{until}.",
    "holding.offers_refused": "holding: the fleet is not taking this machine's contributions since {since} "
                              "({minutes:.0f} min): {detail}. Training continues; the operators can see this. "
                              "Nothing needs to be done on your machine{until}.",
    "holding.other": "holding ({reason}) since {since} ({minutes:.0f} min). Nothing is wrong with your machine; it "
                     "resumes by itself{until}.",
    "holding.until": "; if the fleet is still away at {until} this learner stops and its service starts it again",
    "holding.resumed": "resumed after holding {minutes:.0f} min ({reason}); training continues",
    # ---- refusals a volunteer can cause or fix ------------------------------------------------
    "refused.clock_off": "cannot start: this machine's clock is off by {offset_s:.1f} s (the fleet allows 2.5 s). "
                         "Next step: turn on automatic time ({how}), wait a minute, start again.",
    "refused.clock_unmeasured": "cannot start: the time check could not be completed ({detail}). This machine's "
                                "clock may be fine: the check needs either an internet time server (UDP port 123 "
                                "outbound) or the fleet's relays, and neither gave an answer in agreement. Next "
                                "step: make sure automatic time is on ({how}) and start again in a few minutes; if "
                                "it repeats, the fleet's relays are the likely cause, not your machine.",
    "refused.disk_small": "cannot start: not enough free disk in {where} ({detail}). Next step: free space "
                          "(the first join needs about {need}) and start again.",
    "refused.memory_small": "cannot start: this machine does not have enough free memory for its class ({detail}). "
                            "Next step: close other applications and start again; if it repeats this machine "
                            "cannot run this model.",
    "refused.outbound_blocked": "cannot reach {what} at {target} ({detail}). The learner only dials OUT; nothing "
                                "needs to be opened inbound. Next step: check this machine's internet connection "
                                "and that outbound connections to that address are allowed (firewall, VPN, proxy); "
                                "if other sites work, the fleet may be down: try again later.",
    "refused.old_release": "cannot start: this copy of the learner is older than the run requires ({detail}). "
                           "Next step: install the current release (the same place this one came from) and start "
                           "again.",
    "refused.admission": "the fleet did not admit this machine ({detail}). Next step: {next_step}",
    "refused.admission_expired": "this machine's admission has expired ({detail}). Next step: run the join command "
                                 "again; it asks for a fresh admission and keeps this machine's key.",
    "refused.pin_mismatch": "cannot join: what the fleet's address served does not match the pins in your join "
                            "command ({detail}). Next step: copy the join command again from the operators' page; "
                            "do not continue with changed pins.",
    "refused.config": "cannot start: a local setting is unusable ({detail}). Next step: run the join command again "
                      "exactly as given by the operators.",
    "exit.37": "the training process stopped unexpectedly (exit 37, RANK_FAILED: {detail}). Work already merged by "
               "the fleet is safe. The service starts the learner again by itself; if this repeats, send the "
               "operators the last 50 lines of {log_dir}/rank0.log.",
    "exit.89": "the fleet was busy or unreachable and asked this learner to try again later (exit 89, "
               "RETRY_UNAVAILABLE: {detail}). Nothing is wrong with your machine. The service starts the learner "
               "again by itself.",
    "exit.22": "the fleet did not answer before the start deadline (exit 22, TIMEOUT: {detail}). The learner only "
               "dials OUT. Next step: check the internet connection and that outbound connections to {target} are "
               "allowed; if other sites work, the fleet may be down: the service tries again by itself.",
    "exit.38": "the network helper stopped (exit 38, SIDECAR_EXIT: {detail}). The service starts the learner again "
               "by itself; if this repeats, send the operators {log_dir}/pxp2p.log.",
    "exit.other": "stopped with an error (exit {code}, {status}: {detail}). The service starts the learner again by "
                  "itself; if this repeats, send the operators {log_dir}/supervisor.log.",
    # ---- stop ---------------------------------------------------------------------------------
    "stop.requested": "stop requested ({signal}): stopping the training process now (at most {bound_s:.0f} s). Work "
                      "the fleet already merged is safe; local steps since the last local checkpoint{since_ckpt} are "
                      "not kept and are trained again after the next start.",
    "stop.clean": "stopped cleanly after {took_s:.1f} s. To start again: {restart}",
    "stop.forced": "stopped after {took_s:.1f} s; the training process had to be ended by force. Nothing is damaged: "
                   "the next start restores the last local checkpoint.",
    # ---- degraded -----------------------------------------------------------------------------
    "checkpoint.off": "local checkpoints are OFF: free disk is {free_gib:.0f} GiB and the floor is {floor_gib:.0f} GiB "
                      "({reason}). Training continues, but a restart would go back to the last checkpoint written. "
                      "Next step: free at least {need_gib:.0f} GiB in {where}.",
    "checkpoint.on": "local checkpoints are on again (free disk {free_gib:.0f} GiB).",
}

_lock = threading.Lock()
_out: Optional[Callable[[str], None]] = None


def set_output(fn: Optional[Callable[[str], None]]) -> None:
    """Where lines go (default: this process's stderr, flushed).  A supervisor binds its log."""
    global _out
    _out = fn


class _Fields(dict):
    def __missing__(self, key):  # a missing field never breaks a line
        return "?"


def _one_line(text: object, limit: int = 600) -> str:
    return re.sub(r"\s+", " ", str(text if text is not None else "")).strip()[:limit]


def line(key: str, **fields) -> str:
    """The plain line for ``key`` (never raises; an unknown key prints its name)."""
    try:
        template = TEXTS.get(key)
        if template is None:
            return PREFIX + _one_line(f"{key} {fields}")
        clean = _Fields({k: (_one_line(v, 300) if isinstance(v, str) else v) for k, v in fields.items()})
        return PREFIX + _one_line(template.format_map(clean))
    except Exception:  # noqa: BLE001
        return PREFIX + _one_line(key)


def emit(text: str) -> str:
    try:
        out = _out
        if out is not None:
            out(text)
        else:
            print(text, file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass
    return text


def say(key: str, **fields) -> str:
    return emit(line(key, **fields))


# ----------------------------------------------------------------------------------------- sizes
def human_bytes(n: float) -> str:
    n = float(max(0.0, n))
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n:.0f} B"


def human_time(seconds: float) -> str:
    s = int(max(0.0, seconds))
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    if s >= 60:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s} s"


def _hhmm(ts: Optional[float]) -> str:
    try:
        return time.strftime("%H:%M", time.localtime(float(ts)))
    except Exception:  # noqa: BLE001
        return "?"


# -------------------------------------------------------------------------------------- progress
class Progress:
    """The first join's bytes: at most one line per ``every_s``; a completion line per stage.

    ``update(done, total=None)`` may be called from any thread as often as bytes arrive.  The rate
    is measured over the last ``window_s`` so the time left follows the present speed."""

    def __init__(self, stage: str, *, total: Optional[int] = None, every_s: float = 15.0, window_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, out: Optional[Callable[[str], None]] = None) -> None:
        self.stage = str(stage)
        self.total = int(total) if total else None
        self.every_s = float(every_s)
        self.window_s = float(window_s)
        self._clock = clock
        self._out = out
        self._lock = threading.Lock()
        self._started = clock()
        self._last_line: Optional[float] = None
        self._samples: list[tuple[float, int]] = [(self._started, 0)]
        self.done_bytes = 0
        self.lines = 0
        self.finished = False

    def _write(self, text: str) -> None:
        self.lines += 1
        if self._out is not None:
            try:
                self._out(text)
            except Exception:  # noqa: BLE001
                pass
        else:
            emit(text)

    def _rate(self, now: float) -> float:
        first_t, first_b = self._samples[0]
        span = max(1e-6, now - first_t)
        return max(0.0, (self.done_bytes - first_b) / span)

    def add(self, nbytes: int, total: Optional[int] = None) -> None:
        self.update(self.done_bytes + int(nbytes), total)

    def update(self, done: int, total: Optional[int] = None) -> Optional[str]:
        try:
            now = self._clock()
            with self._lock:
                if self.finished:
                    return None
                if total:
                    self.total = int(total)
                self.done_bytes = max(self.done_bytes, int(done))
                self._samples.append((now, self.done_bytes))
                while len(self._samples) > 2 and now - self._samples[0][0] > self.window_s:
                    self._samples.pop(0)
                if self._last_line is not None and now - self._last_line < self.every_s:
                    return None
                if self._last_line is None and now - self._started < min(1.0, self.every_s):
                    return None                       # no line for something that ends within a second
                self._last_line = now
                rate = self._rate(now)
                if self.total:
                    left = (self.total - self.done_bytes) / rate if rate > 0 else float("inf")
                    text = line("join.progress", stage=self.stage, done=human_bytes(self.done_bytes),
                                total=human_bytes(self.total), percent=100.0 * self.done_bytes / max(1, self.total),
                                rate=human_bytes(rate), left=human_time(left) if left != float("inf") else "unknown time")
                else:
                    text = line("join.progress_unknown", stage=self.stage, done=human_bytes(self.done_bytes),
                                rate=human_bytes(rate))
            self._write(text)
            return text
        except Exception:  # noqa: BLE001
            return None

    def finish(self, *, final: bool = False) -> Optional[str]:
        try:
            with self._lock:
                if self.finished:
                    return None
                self.finished = True
                took = self._clock() - self._started
                text = line("join.done" if final else "join.stage_done", stage=self.stage,
                            done=human_bytes(self.done_bytes), took=human_time(took))
            self._write(text)
            return text
        except Exception:  # noqa: BLE001
            return None


# --------------------------------------------------------------------------------------- holding
_HOLD_EVERY_S = 60.0
_hold_state: dict[str, dict] = {}


def holding(reason: str, since_ts: float, until_ts: Optional[float] = None, *, detail: str = "",
            now: Optional[float] = None, every_s: Optional[float] = None,
            out: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """Say that the learner is holding, at most once a minute per reason.

    ``reason``: ``unreachable`` (no relay answers), ``trunk_stalled`` (the homes publish nothing),
    ``operator_pause`` (the operators' signed pause), ``offers_refused``; anything else prints as
    given.  ``since_ts`` / ``until_ts``: wall-clock seconds (``time.time()``); ``until_ts`` is when
    the learner gives up and its service restarts it, if it does.  ``out``: where the line goes
    (default: this process's stderr; a rank passes ``lambda t: print(t, flush=True)``, its supervisor
    shows the line).  Returns the line when one was printed, else None.  Call :func:`resumed` when the state ends."""
    try:
        now = time.time() if now is None else float(now)
        every = _HOLD_EVERY_S if every_s is None else float(every_s)
        with _lock:
            st = _hold_state.setdefault(str(reason), {"since": float(since_ts), "last": None})
            st["since"] = float(since_ts)
            if st["last"] is not None and 0.0 <= now - st["last"] < every:
                return None
            st["last"] = now
        key = f"holding.{reason}" if f"holding.{reason}" in TEXTS else "holding.other"
        until = line("holding.until", until=_hhmm(until_ts))[len(PREFIX):] if until_ts else ""
        text = line(key, reason=reason, since=_hhmm(since_ts), minutes=max(0.0, (now - float(since_ts)) / 60.0),
                    until=until, detail=detail or "see the lines above")
        return _to(out, text)
    except Exception:  # noqa: BLE001
        return None


def _to(out: Optional[Callable[[str], None]], text: str) -> str:
    if out is None:
        return emit(text)
    try:
        out(text)
    except Exception:  # noqa: BLE001
        pass
    return text


def resumed(reason: str, *, now: Optional[float] = None, out: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """The holding state of ``reason`` ended: one line, if a holding line had been printed."""
    try:
        now = time.time() if now is None else float(now)
        with _lock:
            st = _hold_state.pop(str(reason), None)
        if st is None or st.get("last") is None:
            return None
        return _to(out, line("holding.resumed", reason=reason, minutes=max(0.0, (now - st["since"]) / 60.0)))
    except Exception:  # noqa: BLE001
        return None


def is_holding(reason: Optional[str] = None) -> bool:
    with _lock:
        return bool(_hold_state) if reason is None else str(reason) in _hold_state


# ---------------------------------------------------------------------------------- explanations
def _time_how() -> str:
    if sys.platform == "darwin":
        return "System Settings > General > Date & Time > Set time and date automatically"
    return "sudo timedatectl set-ntp true"


_TARGET = re.compile(r"((?:https?://)?[A-Za-z0-9_.\-\[\]:]+:\d{2,5}|/ip4/[0-9.]+/tcp/\d+)")


def _target_of(text: str, default: str = "the fleet's address in your join command") -> str:
    m = _TARGET.search(text or "")
    return m.group(1) if m else default


def explain_exit(*, exit_class: str, status_name: str, code: int, reason: str = "", context: Optional[dict] = None,
                 log_dir: str = "the learner's logs directory") -> Optional[str]:
    """The plain line for a supervisor exit, or None for a clean stop (code 0).

    ``context``: the supervisor's status body (``clock_offset_ms``, ``clock_source``, ``clock_error``,
    ``bootstrap``) where known."""
    try:
        ctx = dict(context or {})
        code = int(code)
        reason = _one_line(reason, 400)
        low = reason.lower()
        if code == 0:
            return None
        if "clock is not within max_skew/2" in low or status_name == "HEAD_SKEW":
            offset = ctx.get("clock_offset_ms")
            error = ctx.get("clock_error")
            if isinstance(offset, (int, float)) and not error and abs(float(offset)) > 2500.0:
                return line("refused.clock_off", offset_s=abs(float(offset)) / 1000.0, how=_time_how())
            detail = f"time source {ctx.get('clock_source') or 'unknown'}: {error or 'no usable measurement'}"
            if isinstance(offset, (int, float)):
                detail += f"; last reading {float(offset) / 1000.0:+.1f} s"
            return line("refused.clock_unmeasured", detail=detail, how=_time_how())
        if "free space below minimum" in low or "no space left" in low:
            return line("refused.disk_small", where=ctx.get("volume") or "the learner's work directory",
                        detail=reason, need=ctx.get("join_need") or "150 GB on a Spark")
        if "host reserve is below" in low or "out of memory" in low or "memoryerror" in low or "gib available" in low:
            return line("refused.memory_small", detail=reason)
        if status_name == "BINARY_TOO_OLD" or code == 25 or "too old" in low or "version_too_old" in low \
                or "refused_package" in low or "unsupported_version" in low:
            return line("refused.old_release", detail=reason or status_name)
        if status_name in ("EXPIRED", "TOKEN_REJECTED") or "expired" in low:
            return line("refused.admission_expired", detail=reason or status_name)
        if status_name in ("ROLE_REFUSED", "REVOKED", "ROLE_DENIED", "REFUSED_AUTH", "REFUSED_ROLE"):
            return line("refused.admission", detail=reason or status_name,
                        next_step="run the join command again; if it repeats, ask the operators (this machine "
                                  "may have been removed from the run).")
        if code == 37 or status_name == "RANK_FAILED":
            return line("exit.37", detail=reason or "no reason recorded", log_dir=log_dir)
        if code == 89 or status_name == "RETRY_UNAVAILABLE":
            return line("exit.89", detail=reason or "no reason recorded")
        if code in (10, 22) or status_name in ("TIMEOUT", "UNREACHABLE"):
            return line("exit.22", detail=reason or status_name,
                        target=_target_of(str(ctx.get("bootstrap") or "") or reason))
        if code == 38 or status_name == "SIDECAR_EXIT":
            return line("exit.38", detail=reason or "no reason recorded", log_dir=log_dir)
        if code == 36 or exit_class == "config":
            return line("refused.config", detail=reason or status_name)
        return line("exit.other", code=code, status=status_name, detail=reason or "no reason recorded", log_dir=log_dir)
    except Exception:  # noqa: BLE001
        return None


def explain_join_failure(exc: BaseException, *, what: str = "", target: str = "") -> str:
    """The plain line for a failure of the join command (parameters fetch, pins, admission)."""
    try:
        import socket
        import ssl
        import urllib.error

        text = _one_line(f"{type(exc).__name__}: {exc}", 400)
        low = text.lower()
        inner = getattr(exc, "reason", None)
        if isinstance(exc, urllib.error.HTTPError):
            code = int(exc.code)
            if code in (429, 503):
                return line("refused.admission", detail=f"HTTP {code}: the admission service is busy",
                            next_step="wait a few minutes and run the join command again; nothing is wrong with "
                                      "your machine.")
            return line("refused.admission", detail=f"HTTP {code}",
                        next_step="run the join command again exactly as given; if it repeats, ask the operators.")
        if "refused_admission" in low:
            if "http 429" in low or "http 503" in low or "quota" in low or "rate" in low:
                return line("refused.admission", detail=text,
                            next_step="the admission service is busy or at its limit: wait a few minutes and run "
                                      "the join command again; nothing is wrong with your machine.")
            if "expired" in low:
                return line("refused.admission_expired", detail=text)
            return line("refused.admission", detail=text,
                        next_step="run the join command again exactly as given; if it repeats, ask the operators.")
        unreachable = ("timed out" in low or "connection refused" in low or "name or service not known" in low
                       or "nodename nor servname" in low or "unreachable" in low or "connection reset" in low
                       or "errno" in low)
        if not unreachable and (isinstance(exc, ssl.SSLError) or isinstance(inner, ssl.SSLError) or "mismatch" in low
                                or "not issued by" in low or "does not match" in low or "disagrees with" in low
                                or "certificate verify" in low or "refused_bundle" in low):
            return line("refused.pin_mismatch", detail=text)
        if isinstance(exc, (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError, socket.gaierror)) \
                or isinstance(inner, (OSError, socket.timeout)) or unreachable:
            return line("refused.outbound_blocked", what=what or "the fleet", target=target or _target_of(text),
                        detail=text)
        if "no space left" in low or (isinstance(exc, OSError) and getattr(exc, "errno", None) == 28):
            return line("refused.disk_small", where="the learner's work directory", detail=text,
                        need="150 GB on a Spark")
        if "expired" in low:
            return line("refused.admission_expired", detail=text)
        return line("refused.config", detail=text)
    except Exception:  # noqa: BLE001
        return PREFIX + "the join command failed; see the error below"


def _flag_values(argv, flag: str) -> list:
    out = []
    args = [str(a) for a in (argv or [])]
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            out.append(args[i + 1])
        elif arg.startswith(flag + "="):
            out.append(arg.split("=", 1)[1])
    return out


def join_failures_said(main):
    """Decorator of the join command's ``main``: an error leaves with its plain line on stderr first.
    The error itself is not changed (same exception, same exit code, same traceback)."""
    import functools

    @functools.wraps(main)
    def wrapped(argv=None):
        try:
            return main(argv)
        except Exception as exc:
            try:
                import urllib.error

                given = list(sys.argv[1:] if argv is None else argv)
                relays = _flag_values(given, "--relay-url")
                admission_urls = _flag_values(given, "--admission-url")
                admission = "refused_admission" in str(exc).lower() or (
                    isinstance(exc, urllib.error.URLError) and type(exc).__name__ != "PublicParamsError")
                if admission:
                    text = explain_join_failure(exc, what="the admission service",
                                                target=(admission_urls[-1] if admission_urls else ""))
                else:
                    text = explain_join_failure(exc, what="the fleet's parameters address",
                                                target=_target_of(str(exc), ", ".join(relays)))
                print(text, file=sys.stderr, flush=True)
            except Exception:  # noqa: BLE001
                pass
            raise

    return wrapped


# ------------------------------------------------------------------------------------------ stop
def stop_requested(signal_name: str, *, bound_s: float, since_checkpoint_s: Optional[float] = None) -> str:
    since = "" if since_checkpoint_s is None else f" (about {human_time(since_checkpoint_s)} of training)"
    return say("stop.requested", signal=signal_name, bound_s=bound_s, since_ckpt=since)


def stopped(*, took_s: float, forced: bool = False, restart: str = "start the service again, or run the same "
                                                                 "command") -> str:
    return say("stop.forced" if forced else "stop.clean", took_s=took_s, restart=restart)
