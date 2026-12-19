"""Each relay of a host supervised on its own (RELAY_DEATH.md).

The relay launcher used to end every relay of the host when one of them exited. With ``relays
--supervise`` the launcher hands its children to ``RelaySupervisor``: a relay that exits is started
again, alone, after a backoff; the other relays are never signalled; a relay that is up but does not
serve yet prints one progress line every few seconds until its ports are open.

When no relay of the host is running and the committed head has gone stale meanwhile (every relay away
for longer than the run's staleness bound), no relay can publish the next head by itself. The launcher
then asks ``before_start`` to issue the root-signed, single-use re-entry record the operator procedure
issues (``mesh/control/blackout_resume.py``) before it starts the first relay; see ``resume_if_stale``.

The class starts and watches processes and nothing else. It holds no key and plays no relay.
"""
from __future__ import annotations

import os
import signal
import time
from pathlib import Path
from typing import Callable


def process_table() -> dict[int, tuple[int, int]]:
    """pid -> (parent pid, start time in clock ticks), from Linux ``/proc``; empty elsewhere."""
    out: dict[int, tuple[int, int]] = {}
    proc = Path('/proc')
    if not proc.is_dir():
        return out
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        # pid (comm) state ppid ... starttime is field 22; comm may hold spaces and parentheses.
        fields = stat.rsplit(')', 1)[-1].split()
        if len(fields) > 19 and fields[1].isdigit() and fields[19].isdigit():
            out[int(entry.name)] = (int(fields[1]), int(fields[19]))
    return out


def descendants(root: int, table: dict[int, tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """(pid, start time) of every living descendant of ``root``.

    A relay starts its sidecar in a session of its own, and the sidecar its schema worker. When the
    relay itself is killed they survive and keep its discovery port, which would stop the next start
    of this relay. The supervisor notes them while the relay lives and ends exactly those afterwards
    (same pid AND same start time: a reused pid is never signalled).
    """
    table = process_table() if table is None else table
    kids: dict[int, list[int]] = {}
    for pid, (ppid, _start) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out, stack = [], [int(root)]
    while stack:
        for pid in kids.get(stack.pop(), ()):
            out.append((pid, table[pid][1]))
            stack.append(pid)
    return sorted(out)


def end_leftovers(noted: list[tuple[int, int]], *, grace_s: float = 5.0, table=process_table,
                  kill=os.kill, sleep=time.sleep, clock=time.monotonic) -> list[int]:
    """SIGTERM, then SIGKILL after ``grace_s``, those noted children of a dead relay that still live."""
    def living() -> list[int]:
        now = table()
        return [pid for pid, start in noted if pid in now and now[pid][1] == start and pid != os.getpid()]
    left = living()
    for pid in left:
        try:
            kill(pid, signal.SIGTERM)
        except OSError:
            pass
    end = clock() + grace_s
    while left and clock() < end and living():
        sleep(0.1)
    for pid in living():
        try:
            kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return left


class RelaySupervisor:
    """One entry per relay index; ``poll()`` is called from the launcher's loop.

    ``spawn(index)`` starts that relay and returns its ``Popen``. ``probe(index)`` is true when the
    relay's ports accept a connection. ``before_start(index, none_running)`` runs before every start
    made by the supervisor (never for a process handed over by ``adopt``); ``none_running`` is true
    when no relay of this supervisor is alive at that moment. ``status(index)`` is a short text for
    the progress line (the last line of the relay's log). ``children(pid)`` lists a relay's living
    descendants (noted every ``children_every_s``); ``end_leftovers(noted)`` ends them after its exit.
    ``none_serving(for_s)`` is called every ``none_serving_every_s`` while every relay is up, none
    serves, and the youngest has been up for ``none_serving_after_s``: relays that came back together
    after the head went stale wait for each other for ever unless someone issues the re-entry record.
    ``stale_while_serving()`` is called every ``stale_every_s`` while EVERY relay is up and its ports
    answer: the committed head can go stale under relays that never stopped (the control store without
    a quorum for longer than the staleness bound), and their open ports say nothing about it.

    A relay whose ports already answer when the supervisor is about to start it for the first time is
    one that an earlier launcher left running (the launcher itself was killed; its relays are sessions
    of their own and live on). It is not started a second time: the supervisor watches its ports and
    starts a relay of its own only when they have stopped answering for ``adopted_gone_s``.
    """

    def __init__(self, *, spawn: Callable, probe: Callable, before_start: Callable | None = None,
                 children: Callable | None = None, end_leftovers: Callable | None = None,
                 status: Callable | None = None, children_every_s: float = 3.0,
                 read_bytes: Callable | None = None,
                 none_serving: Callable | None = None, none_serving_after_s: float = 45.0,
                 none_serving_every_s: float = 30.0, adopted_gone_s: float = 5.0,
                 stale_while_serving: Callable | None = None, stale_every_s: float = 30.0,
                 clock: Callable = time.monotonic, log: Callable = print,
                 backoff_s: float = 1.0, backoff_max_s: float = 30.0, stable_s: float = 120.0,
                 progress_every_s: float = 10.0, slow_s: float = 60.0):
        self._spawn, self._probe, self._before_start = spawn, probe, before_start
        self._children, self._end_leftovers, self._status = children, end_leftovers, status
        self.children_every_s = float(children_every_s)
        self._none_serving = none_serving
        self._read_bytes = read_bytes
        self.none_serving_after_s, self.none_serving_every_s = float(none_serving_after_s), float(none_serving_every_s)
        self._none_serving_at = None
        self._stale_while_serving, self.stale_every_s, self._stale_at = stale_while_serving, float(stale_every_s), None
        self.adopted_gone_s = float(adopted_gone_s)
        self._clock, self._log = clock, log
        self.backoff_s, self.backoff_max_s, self.stable_s = float(backoff_s), float(backoff_max_s), float(stable_s)
        self.progress_every_s, self.slow_s = float(progress_every_s), float(slow_s)
        self.relays: dict[int, dict] = {}
        self.all_ready_announced = False

    def _entry(self, index: int) -> dict:
        return self.relays.setdefault(int(index), dict(
            proc=None, pid=None, started_at=None, ready=False, ready_at=None, restarts=0,
            backoff=self.backoff_s, next_start_at=None, last_progress=None, noted=[], noted_at=None,
            foreign=False, foreign_gone_since=None))

    def adopt(self, index: int, proc) -> None:
        """A relay the launcher has just started itself."""
        ent = self._entry(index)
        now = self._clock()
        ent.update(proc=proc, pid=proc.pid, started_at=now, ready=False, last_progress=now, noted=[], noted_at=None)

    def schedule(self, index: int, delay_s: float = 0.0) -> None:
        """A relay the supervisor is to start itself (with ``before_start``)."""
        ent = self._entry(index)
        ent.update(proc=None, next_start_at=self._clock() + float(delay_s))

    def procs(self) -> list:
        return [ent['proc'] for ent in self.relays.values() if ent['proc'] is not None]

    def restart_all(self, reason: str, *, kill: bool = False) -> list[int]:
        """End every relay this supervisor started (SIGTERM, the relay's own clean stop; SIGKILL with
        ``kill``): their exits are then handled as any exit, so each is started again through
        ``before_start``, the first of them with ``none_running`` true. A relay left running by an
        earlier launcher is not this supervisor's to end. Returns the indexes that were signalled."""
        ended = []
        for index in sorted(self.relays):
            ent = self.relays[index]
            proc = ent['proc']
            if ent['foreign'] or proc is None or proc.poll() is not None:
                continue
            try:
                proc.kill() if kill else proc.terminate()
                ended.append(index)
            except OSError:
                pass
        self._log(f'[relays] RESTART_ALL {"SIGKILL" if kill else "SIGTERM"} relays={ended} reason={reason}')
        return ended

    def youngest_start_s(self) -> float | None:
        """Seconds since the most recent start of a relay by this supervisor; ``None`` when it started none."""
        now = self._clock()
        ages = [now - e['started_at'] for e in self.relays.values() if e['started_at'] is not None and not e['foreign']]
        return min(ages) if ages else None

    def none_running(self) -> bool:
        return not any(ent['foreign'] or (ent['proc'] is not None and ent['proc'].poll() is None)
                       for ent in self.relays.values())

    def all_ready(self) -> bool:
        return bool(self.relays) and all(ent['ready'] for ent in self.relays.values())

    def poll(self) -> None:
        now = self._clock()
        # First every exit, so that a start below sees whether any relay is still running.
        for index in sorted(self.relays):
            ent = self.relays[index]
            proc = ent['proc']
            if proc is None:
                continue
            if proc.poll() is None:
                if self._children is not None and (ent['noted_at'] is None
                                                   or now - ent['noted_at'] >= self.children_every_s):
                    ent['noted_at'] = now
                    try:
                        ent['noted'] = list(self._children(ent['pid']))
                    except Exception:
                        pass
                continue
            ran = now - (ent['started_at'] if ent['started_at'] is not None else now)
            if ran >= self.stable_s:
                ent['backoff'] = self.backoff_s
            delay = ent['backoff']
            ent['backoff'] = min(self.backoff_max_s, ent['backoff'] * 2.0)
            others = [i for i in sorted(self.relays) if i != index and self.relays[i]['proc'] is not None
                      and self.relays[i]['proc'].poll() is None]
            self._log(f'[relays] relay-{index} EXITED code={proc.returncode} pid={ent["pid"]} ran_s={ran:.0f} '
                      f'restart_in_s={delay:.0f} others_running={others} (not touched)')
            if self._end_leftovers is not None and ent['noted']:
                try:
                    left = self._end_leftovers(ent['noted'])
                    if left:
                        self._log(f'[relays] relay-{index} ended {len(left)} leftover children of pid {ent["pid"]}')
                except Exception as exc:  # the restart goes on; a held port shows in the progress line
                    self._log(f'[relays] relay-{index} leftover cleanup failed: {type(exc).__name__}: {exc}')
            ent.update(proc=None, ready=False, ready_at=None, next_start_at=now + delay)
        for index in sorted(self.relays):
            ent = self.relays[index]
            if ent['foreign']:
                # Left running by an earlier launcher: only its ports can be watched.
                if self._probe(index):
                    ent['foreign_gone_since'] = None
                elif ent['foreign_gone_since'] is None:
                    ent['foreign_gone_since'] = now
                elif now - ent['foreign_gone_since'] >= self.adopted_gone_s:
                    self._log(f'[relays] relay-{index} LEFT_RUNNING_RELAY_GONE ports closed for_s='
                              f'{now - ent["foreign_gone_since"]:.0f}; starting it')
                    ent.update(foreign=False, foreign_gone_since=None, ready=False, ready_at=None, next_start_at=now)
                continue
            if ent['proc'] is None:
                if ent['next_start_at'] is None or now < ent['next_start_at']:
                    continue
                if ent['restarts'] == 0 and self._probe(index):
                    ent.update(foreign=True, foreign_gone_since=None, ready=True, ready_at=now, next_start_at=None)
                    self._log(f'[relays] relay-{index} ALREADY_SERVING left running by an earlier launcher; '
                              f'not started again, its ports are watched')
                    continue
                try:
                    if self._before_start is not None:
                        self._before_start(index, self.none_running())
                    proc = self._spawn(index)
                except Exception as exc:
                    delay = ent['backoff']
                    ent['backoff'] = min(self.backoff_max_s, ent['backoff'] * 2.0)
                    ent['next_start_at'] = now + delay
                    self._log(f'[relays] relay-{index} START_FAILED {type(exc).__name__}: {exc} retry_in_s={delay:.0f}')
                    continue
                ent['restarts'] += 1
                ent.update(proc=proc, pid=proc.pid, started_at=now, ready=False, ready_at=None,
                           next_start_at=None, last_progress=now, noted=[], noted_at=None)
                self._log(f'[relays] relay-{index} STARTED pid={proc.pid} starts_by_supervisor={ent["restarts"]}')
                continue
            if ent['ready']:
                continue
            waited = now - ent['started_at']
            if self._probe(index):
                ent.update(ready=True, ready_at=now)
                self._log(f'[relays] relay-{index} READY after_s={waited:.1f} pid={ent["pid"]} '
                          f'starts_by_supervisor={ent["restarts"]}')
                continue
            if now - ent['last_progress'] >= self.progress_every_s:
                ent['last_progress'] = now
                text = ''
                if self._status is not None:
                    try:
                        text = str(self._status(index) or '')[:200]
                    except Exception:
                        text = ''
                word = 'CATCHING_UP'
                if waited >= self.slow_s:
                    word = 'CATCHING_UP_SLOW'
                read = ''
                if self._read_bytes is not None:
                    # A starting relay is silent while it reads its blobs; the bytes show it works.
                    try:
                        read = f' read_gb={self._read_bytes(ent["pid"]) / 1e9:.1f}'
                    except Exception:
                        read = ''
                self._log(f'[relays] relay-{index} {word} for_s={waited:.0f} pid={ent["pid"]}{read} last_log={text!r}')
        if not self.all_ready_announced and self.all_ready():
            self.all_ready_announced = True
        if self._none_serving is not None and self.relays:
            ents = list(self.relays.values())
            if (all(e['proc'] is not None and e['proc'].poll() is None and not e['foreign'] for e in ents)
                    and not any(e['ready'] for e in ents)):
                youngest = min(now - e['started_at'] for e in ents)
                if youngest >= self.none_serving_after_s and (
                        self._none_serving_at is None or now - self._none_serving_at >= self.none_serving_every_s):
                    self._none_serving_at = now
                    try:
                        self._none_serving(youngest)
                    except Exception as exc:
                        self._log(f'[relays] none-serving hook failed: {type(exc).__name__}: {exc}')
        if self._stale_while_serving is not None and self.relays:
            if all(e['ready'] and (e['foreign'] or (e['proc'] is not None and e['proc'].poll() is None))
                   for e in self.relays.values()):
                if self._stale_at is None:
                    self._stale_at = now  # the first look comes one period after every relay serves
                elif now - self._stale_at >= self.stale_every_s:
                    self._stale_at = now
                    try:
                        self._stale_while_serving()
                    except Exception as exc:
                        self._log(f'[relays] stale-head hook failed: {type(exc).__name__}: {exc}')
            else:
                self._stale_at = None


class StaleHeadWatch:
    """What ``relays --supervise --auto-resume`` does about a head that has gone stale under relays
    that are up and whose ports answer (the control store without a quorum for longer than the
    staleness bound; seen on real hardware: every relay then refuses with HEAD_STALE for ever).

    ``look()`` is the supervisor's ``stale_while_serving`` hook. ``resume()`` is the re-entry step: it
    returns a record when the committed head is stale and ``None`` when it is fresh. Relays that are
    already running were seen NOT to use such a record, so it is only the test of staleness here:
    when the head is still stale ``restart_after_s`` after it was first seen stale, every relay is ended
    (``restart(kill)``) and starts again through the path that re-enters.

    At most one such restart per ``restart_gap_s``: relays that are restarted a second time before
    their sidecars have accepted a head that carries the peer records of the first restart were seen
    to exit at every start afterwards (an unpublished measurement). Inside
    the gap the watch goes on asking the step (a record is issued while the head is stale, and
    running relays sometimes do use it) and logs; it restarts nothing. A relay that is still there
    after a restart of this watch is killed by the next one.
    """

    def __init__(self, *, resume: Callable, restart: Callable, restart_after_s: float = 60.0,
                 restart_gap_s: float = 600.0, youngest_start_s: Callable | None = None,
                 clock: Callable = time.monotonic, log: Callable = print):
        self._resume, self._restart = resume, restart
        self._youngest_start_s = youngest_start_s
        self.restart_after_s, self.restart_gap_s = float(restart_after_s), float(restart_gap_s)
        self._clock, self._log = clock, log
        self.stale_since = None
        self.restarts = 0
        self.last_restart = None
        self._held_logged = False

    def look(self) -> None:
        now = self._clock()
        out = self._resume()
        if out is None:
            if self.stale_since is not None:
                self._log('[relays] STALE_HEAD_CLEARED the head is fresh again')
            self.stale_since, self._held_logged = None, False
            return
        if self.stale_since is None:
            self.stale_since = now
            self._log(f'[relays] STALE_HEAD_UNDER_SERVING_RELAYS seen; relays are ended if it is still '
                      f'stale in {self.restart_after_s:.0f} s')
            return
        if now - self.stale_since < self.restart_after_s:
            return
        # The gap counts from the watch's own restart and from ANY start of a relay (the launcher's
        # first start, a relay the supervisor started again after a crash): the second restart that
        # must not come soon is a second one of any kind.
        since = None if self.last_restart is None else now - self.last_restart
        young = self._youngest_start_s() if self._youngest_start_s is not None else None
        if young is not None and (since is None or young < since):
            since = young
        if since is not None and since < self.restart_gap_s:
            if not self._held_logged:
                self._held_logged = True
                self._log(f'[relays] STALE_HEAD_STILL_THERE a relay was started {since:.0f} s ago; '
                          f'no restart before {self.restart_gap_s:.0f} s (an operator is needed if this stays)')
            return
        self._restart(self.restarts > 0)
        self.restarts += 1
        self.last_restart = now
        self.stale_since, self._held_logged = now, False


def process_read_bytes(pid: int) -> int:
    """Bytes the process has read so far (``rchar`` of Linux ``/proc/<pid>/io``)."""
    for line in Path(f'/proc/{int(pid)}/io').read_text(encoding='utf-8').splitlines():
        if line.startswith('rchar:'):
            return int(line.split()[1])
    raise OSError('no rchar')


def log_tail_line(path: Path, *, max_bytes: int = 4096) -> str:
    """The last non-empty line of a log file, for the progress line."""
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            lines = [ln for ln in fh.read().decode('utf-8', 'replace').splitlines() if ln.strip()]
    except OSError:
        return ''
    return lines[-1].strip() if lines else ''


def resume_if_stale(*, work: Path, run_dir: Path, endpoints: list[str], log: Callable = print,
                    now_ms: int | None = None, ttl_ms: int = 600_000, refresh_volumes: bool = True) -> dict | None:
    """Issue the re-entry record when the committed head is stale; ``None`` when it is fresh.

    Called when no relay of this host is running (``refresh_volumes``: the relays' expired peer
    records are re-signed in their volumes, as the operator procedure does with the relays stopped),
    or when every relay is up and none serves (``refresh_volumes=False``: the volumes belong to the
    running relays and are not touched). It is the operator's
    ``authorize-blackout-resume`` done by the launcher that holds the run's root seed on the control
    host: the record names the exact committed head, is single-use and expires (``ttl_ms``); a relay
    still checks everything ``verify_blackout_reentry`` checks. Nothing is issued while the head is
    within the staleness bound (the library refuses, and that refusal is the answer ``None``).
    """
    from mesh.control import blackout_resume as br
    from mesh.control.client import EtcdControlStore
    from mesh.wire.status import DynError, DynStatus as D

    seed_path = Path(work) / 'keys' / 'root.seed'
    if not seed_path.is_file():
        log(f'[relays] RESUME_SKIPPED no root seed at {seed_path}')
        return None
    store = EtcdControlStore(list(endpoints))
    try:
        try:
            out = br.authorize_blackout_reentry(
                store, run_dir=Path(run_dir), root_seed=seed_path.read_bytes(), now_ms=now_ms,
                ttl_ms=int(ttl_ms), volumes_dir=(Path(work) / 'volumes') if refresh_volumes else None)
        except DynError as exc:
            if exc.status == D.REFUSED_STATE:
                # Nothing to re-enter: the head is fresh, or the run has no head yet (its first start).
                if 'not stale' not in str(exc):
                    log(f'[relays] RESUME_NOT_NEEDED {exc}')
                return None
            log(f'[relays] RESUME_REFUSED {exc.status.name}: {exc}')
            raise
    finally:
        store.close()
    log(f'[relays] RESUME_AUTHORIZED head_seq={out["durable_head_seq"]} head_age_s={out["head_age_s"]} '
        f'ttl_s={out["granted_ttl_s"]} refreshed_peers={len(out["refreshed_peers"])} '
        f'bootstrap_refreshed={out["bootstrap_refreshed"]}')
    return out
